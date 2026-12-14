"""How Slurm's commands are run, and what Slurm has to say before a job counts
as gone."""

import subprocess
from collections.abc import Callable
from typing import Any

import pytest

from furu import slurm

FORGOTTEN = "slurm_load_jobs error: Invalid job id specified\n"
SQUEUE = (
    *("squeue", "--all", "--array", "--noheader"),
    *("-O", "JobID: ,State: ,RestartCnt"),
    *("-j", "123"),
)
SACCT = (
    *("sacct", "-D", "-X", "--noheader", "--parsable2"),
    *("-o", "JobIDRaw,Restarts,State,Reason", "-j", "123"),
)

Answers = Callable[..., list[tuple[str, ...]]]


def _failed(name: str, stderr: str = "", stdout: str = "") -> Exception:
    return subprocess.CalledProcessError(1, name, output=stdout, stderr=stderr)


@pytest.fixture
def answers(monkeypatch: pytest.MonkeyPatch) -> Answers:
    """Answer Slurm's commands from a table: text is printed, an exception raised.

    A command with no answer is one the machine does not have. Returns the
    commands that were run.
    """

    def install(
        cluster: str | None = "sc", **table: str | Exception
    ) -> list[tuple[str, ...]]:
        ran: list[tuple[str, ...]] = []

        def fake(*argv: str) -> str:
            ran.append(argv)
            answer = table.get(argv[0], FileNotFoundError(argv[0]))
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(slurm, "run", fake)
        monkeypatch.setattr(slurm, "cluster", lambda: cluster)
        return ran

    return install


# --- running a command -------------------------------------------------------


def test_a_command_runs_without_what_changes_its_output_or_its_cluster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SQUEUE_FORMAT", "%i")
    monkeypatch.setenv("SQUEUE_STATES", "RUNNING")
    monkeypatch.setenv("SACCT_FORMAT", "JobID")
    monkeypatch.setenv("SLURM_CLUSTERS", "elsewhere")
    monkeypatch.setenv("SLURM_CONF", "/etc/slurm/slurm.conf")
    seen: dict[str, Any] = {}

    def fake(argv: tuple[str, ...], **how: Any) -> subprocess.CompletedProcess[str]:
        seen.update(how, argv=argv)
        return subprocess.CompletedProcess(argv, 0, stdout="123 RUNNING\n")

    monkeypatch.setattr(slurm.subprocess, "run", fake)

    assert slurm.run("squeue", "-j", "123") == "123 RUNNING\n"

    environment = seen.pop("env")
    assert environment["SLURM_CONF"] == "/etc/slurm/slurm.conf"
    assert not {"SQUEUE_FORMAT", "SQUEUE_STATES", "SACCT_FORMAT", "SLURM_CLUSTERS"} & (
        environment.keys()
    )
    assert seen == {
        "argv": ("squeue", "-j", "123"),
        "check": True,
        "capture_output": True,
        "text": True,
        "timeout": 60.0,
        "input": None,
    }

    # What sbatch reads when it is given no script file.
    slurm.run("sbatch", "--parsable", input="#!/bin/bash\n")
    assert (seen["argv"], seen["input"]) == (("sbatch", "--parsable"), "#!/bin/bash\n")


def test_a_job_knows_its_cluster_from_its_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "sc")
    monkeypatch.setattr(slurm, "run", lambda *argv: pytest.fail("asked"))

    assert slurm.cluster() == "sc"


def test_the_controller_is_asked_for_the_cluster_once_it_has_answered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = "Configuration data as of now\nClusterName             = other\nX = 1\n"
    answers: list[str | Exception] = [
        FileNotFoundError("scontrol"),
        subprocess.TimeoutExpired("scontrol", 60.0),
        "X = 1\n",
        config,
    ]
    ran: list[tuple[str, ...]] = []

    def fake(*argv: str) -> str:
        ran.append(argv)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(slurm, "run", fake)

    # No Slurm returns None; scontrol errors fail loudly and are not cached.
    assert slurm.cluster() is None
    with pytest.raises(subprocess.TimeoutExpired):
        slurm.cluster()
    with pytest.raises(ValueError, match="ClusterName"):
        slurm.cluster()
    assert [slurm.cluster() for _ in range(3)] == ["other"] * 3
    assert ran == [("scontrol", "show", "config")] * 4

    slurm._cluster = None
    answers.append(config.replace("other", "third"))
    assert slurm.cluster() == "third"


# --- whether a job is gone ---------------------------------------------------


def test_a_job_the_queue_forgot_and_accounting_ended_cleanly_is_gone(
    answers: Answers,
) -> None:
    ran = answers(squeue=_failed("squeue", FORGOTTEN), sacct="123|0|COMPLETED|None\n")

    assert slurm.gone("sc", "123", 0)
    assert ran == [SQUEUE, SACCT]


@pytest.mark.parametrize(
    ("restart", "accounted"),
    [
        (0, "123|0|FAILED|None\n"),
        (0, "123|0|CANCELLED by 24928|None\n"),
        (0, "123|0|TIMEOUT|None\n"),
        (0, "123|0|OUT_OF_MEMORY|None\n"),
        (0, "123|0|DEADLINE|None\n"),
        (0, "123|0|REVOKED|None\n"),
        (0, "123|0|PREEMPTED|None\n"),
        # A row for each time a requeued job ran.
        (2, "123|0|PREEMPTED|None\n123|1|PREEMPTED|BeginTime\n123|2|COMPLETED|None\n"),
        (0, "123|0|REQUEUED|None\n123|1|COMPLETED|None\n"),
        (1, "123|0|REQUEUED|None\n123|1|COMPLETED|None\n"),
        (0, "123|1|FAILED|None\n123|0|REQUEUED|None\n"),
        # A later restart hit NODE_FAIL, but restart 0 itself ended cleanly.
        (0, "123|0|REQUEUED|None\n123|1|NODE_FAIL|None\n"),
        # An earlier restart hit NODE_FAIL, but restart 1 itself ended cleanly.
        (1, "123|0|NODE_FAIL|None\n123|1|COMPLETED|None\n"),
        # Slurm stamped the requeued run with the incremented Restarts count,
        # and the whole job ended cleanly past restart 0.
        (0, "123|1|REQUEUED|ReqNodeNotAvail\n123|1|COMPLETED|Dependency\n"),
        (1, "123|1|REQUEUED|ReqNodeNotAvail\n123|1|COMPLETED|Dependency\n"),
        # The other tasks of its array say nothing about it.
        (
            0,
            "122|0|RUNNING|None\n123|0|COMPLETED|None\n124|0|NODE_FAIL|Kill task failed\n",
        ),
    ],
)
def test_every_clean_end_is_gone(
    restart: int, accounted: str, answers: Answers
) -> None:
    # The queue can also answer with nothing for a job it has forgotten.
    answers(squeue="", sacct=accounted)

    assert slurm.gone("sc", "123", restart)


@pytest.mark.parametrize(
    "queued",
    [
        "123 COMPLETED 0\n",
        "123 CANCELLED 0\n",
        "123 PREEMPTED 0\n",
        # The other tasks of its array are listed with it, and may be running.
        "122 RUNNING 0\n123 TIMEOUT 0\n124 PENDING 0\n",
    ],
)
def test_a_job_the_queue_still_remembers_as_ended_is_gone(
    queued: str, answers: Answers
) -> None:
    ran = answers(squeue=queued, sacct="123|0|COMPLETED|None\n")

    assert slurm.gone("sc", "123", 0)
    assert ran == [SQUEUE, SACCT]


@pytest.mark.parametrize(
    ("queued", "accounted"),
    [
        # Requeued and waiting in PENDING (even if accounting has not logged
        # the pending row yet).
        ("123 PENDING 6\n", "123|5|REQUEUED|BeginTime\n"),
        ("123 PENDING 6\n", "123|5|REQUEUED|BeginTime\n123|6|PENDING|BeginTime\n"),
        # The same Slurm job is already running a newer restart.
        ("123 RUNNING 6\n", "123|5|REQUEUED|BeginTime\n123|6|RUNNING|BeginTime\n"),
        ("123 CONFIGURING 6\n", "123|5|PREEMPTED|BeginTime\n"),
        ("123 SUSPENDED 6\n", "123|5|REQUEUED|BeginTime\n"),
        ("123 STOPPED 6\n", "123|5|REQUEUED|BeginTime\n"),
        ("123 COMPLETED 6\n", "123|5|REQUEUED|BeginTime\n123|6|COMPLETED|BeginTime\n"),
    ],
)
def test_an_earlier_restart_of_a_requeued_job_is_gone(
    queued: str, accounted: str, answers: Answers
) -> None:
    ran = answers(squeue=queued, sacct=accounted)

    assert slurm.gone("sc", "123", 5)
    assert ran == [SQUEUE, SACCT]


@pytest.mark.parametrize(
    ("restart", "queued"),
    [
        (0, "123 RUNNING 0\n"),
        (0, "123 PENDING 0\n"),
        (0, "123 COMPLETING 0\n"),
        (0, "123 STAGE_OUT 0\n"),
        (0, "123 REQUEUED 0\n"),
        (0, "123 NODE_FAIL 0\n"),
        (0, "123 BOOT_FAIL 0\n"),
        (0, "123 SOMETHING_NEW 0\n"),
        (0, "122 COMPLETED 0\n123 RUNNING 0\n"),
        # The job is still tearing down (or failed uncleanly) even if RestartCnt
        # already incremented.
        (5, "123 COMPLETING 6\n"),
        (5, "123 STAGE_OUT 6\n"),
        (5, "123 REQUEUED 6\n"),
        (5, "123 REQUEUE_HOLD 6\n"),
        (5, "123 REQUEUE_FED 6\n"),
        (5, "123 SIGNALING 6\n"),
        (5, "123 NODE_FAIL 6\n"),
        (5, "123 BOOT_FAIL 6\n"),
        (5, "123 SOMETHING_NEW 6\n"),
        # Asking about the current or a future restart.
        (6, "123 PENDING 6\n"),
        (6, "123 RUNNING 6\n"),
        (6, "123 COMPLETED 5\n"),
    ],
)
def test_a_job_the_queue_lists_as_anything_else_is_not_gone(
    restart: int, queued: str, answers: Answers
) -> None:
    ran = answers(squeue=queued, sacct=f"123|{restart}|COMPLETED|None\n")

    assert not slurm.gone("sc", "123", restart)
    assert ran == [SQUEUE]  # accounting is not asked


@pytest.mark.parametrize(
    ("restart", "queued", "accounted"),
    [
        (0, _failed("squeue", FORGOTTEN), ""),  # accounting is behind the queue
        (0, _failed("squeue", FORGOTTEN), "123|0|NODE_FAIL|None\n"),
        (0, _failed("squeue", FORGOTTEN), "123|0|BOOT_FAIL|None\n"),
        (0, _failed("squeue", FORGOTTEN), "123|0|COMPLETED|Kill task failed\n"),
        (
            0,
            _failed("squeue", FORGOTTEN),
            "123|0|FAILED|kill task failed on node jagupard26\n",
        ),
        (0, _failed("squeue", FORGOTTEN), "123|0|RUNNING|None\n"),
        (0, _failed("squeue", FORGOTTEN), "123|0|PENDING|None\n"),
        # Requeued, and the row of the run that followed is not there yet.
        (0, _failed("squeue", FORGOTTEN), "123|0|REQUEUED|None\n"),
        (1, _failed("squeue", FORGOTTEN), "123|1|REQUEUED|None\n"),
        (1, _failed("squeue", FORGOTTEN), "123|0|REQUEUED|None\n123|1|RUNNING|None\n"),
        (
            0,
            _failed("squeue", FORGOTTEN),
            "123|0|NODE_FAIL|None\n123|1|COMPLETED|None\n",
        ),
        (0, _failed("squeue", FORGOTTEN), "123|0|SOMETHING_NEW|None\n"),
        (0, _failed("squeue", FORGOTTEN), "124|0|COMPLETED|None\n"),  # another job only
        # Accounting is behind a later restart: only an earlier restart's row exists.
        (1, _failed("squeue", FORGOTTEN), "123|0|COMPLETED|None\n"),
        # Queue moved on to restart 1, but restart 0 ended uncleanly or accounting lags.
        (0, "123 RUNNING 1\n", "123|0|NODE_FAIL|None\n123|1|RUNNING|BeginTime\n"),
        (
            0,
            "123 PENDING 1\n",
            "123|0|REQUEUED|Kill task failed\n123|1|PENDING|BeginTime\n",
        ),
        (0, "123 PENDING 1\n", "123|0|RUNNING|None\n"),
        (0, "123 PENDING 1\n", ""),
        # Slurm bumped Restarts onto run 0's row, while run 1 is still active
        # or ended uncleanly.
        (0, "123 RUNNING 1\n", "123|1|REQUEUED|None\n123|1|RUNNING|None\n"),
        (
            0,
            _failed("squeue", FORGOTTEN),
            "123|1|NODE_FAIL|None\n123|1|COMPLETED|None\n",
        ),
        (
            1,
            _failed("squeue", FORGOTTEN),
            "123|1|REQUEUED|None\n123|1|NODE_FAIL|None\n",
        ),
    ],
)
def test_an_end_accounting_does_not_call_clean_is_not_gone(
    restart: int, queued: str | Exception, accounted: str, answers: Answers
) -> None:
    answers(squeue=queued, sacct=accounted)

    assert not slurm.gone("sc", "123", restart)


@pytest.mark.parametrize(
    ("table", "error"),
    [
        # The queue fails for another reason than a forgotten job.
        (
            {
                "squeue": _failed("squeue", "slurm_load_jobs error: Socket timed out"),
                "sacct": "123|0|COMPLETED|None\n",
            },
            subprocess.CalledProcessError,
        ),
        # It printed something before it failed.
        (
            {
                "squeue": _failed("squeue", FORGOTTEN, stdout="123 RUNNING 0\n"),
                "sacct": "123|0|COMPLETED|None\n",
            },
            subprocess.CalledProcessError,
        ),
        (
            {
                "squeue": subprocess.TimeoutExpired("squeue", 60.0),
                "sacct": "123|0|COMPLETED|None\n",
            },
            subprocess.TimeoutExpired,
        ),
        (
            {"squeue": "", "sacct": _failed("sacct", "sacct: error")},
            subprocess.CalledProcessError,
        ),
        (
            {"squeue": "", "sacct": subprocess.TimeoutExpired("sacct", 60.0)},
            subprocess.TimeoutExpired,
        ),
        ({"squeue": ""}, FileNotFoundError),  # a Slurm machine without sacct
        ({}, FileNotFoundError),  # a Slurm machine without squeue
        ({"squeue": "123\n", "sacct": "123|0|COMPLETED|None\n"}, ValueError),
        ({"squeue": "123 RUNNING\n", "sacct": "123|0|COMPLETED|None\n"}, ValueError),
        (
            {"squeue": "123 RUNNING x\n", "sacct": "123|0|COMPLETED|None\n"},
            ValueError,
        ),
        (
            {"squeue": "123 RUNNING 0 extra\n", "sacct": "123|0|COMPLETED|None\n"},
            ValueError,
        ),
        ({"squeue": "", "sacct": "123|0|COMPLETED\n"}, ValueError),
        ({"squeue": "", "sacct": "123|x|COMPLETED|None\n"}, ValueError),
        (
            {"squeue": "", "sacct": "123|0|COMPLETED|None\nnot a row at all\n"},
            ValueError,
        ),
    ],
)
def test_a_slurm_failure_or_unexpected_output_raises(
    table: dict[str, str | Exception], error: type[Exception], answers: Answers
) -> None:
    answers(**table)

    with pytest.raises(error):
        slurm.gone("sc", "123", 0)


@pytest.mark.parametrize("cluster", ["other", None])
def test_a_job_of_another_cluster_is_not_gone_and_slurm_is_not_asked(
    cluster: str | None, answers: Answers
) -> None:
    ran = answers(cluster, squeue="", sacct="123|0|COMPLETED|None\n")

    assert not slurm.gone("sc", "123", 0)
    assert ran == []


def test_the_cluster_a_job_is_checked_against_is_asked_of_the_controller_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[str] = []

    def fake(*argv: str) -> str:
        ran.append(argv[0])
        return {
            "scontrol": "ClusterName = sc\n",
            "squeue": "",
            "sacct": "123|0|COMPLETED|None\n",
        }[argv[0]]

    monkeypatch.setattr(slurm, "run", fake)

    assert slurm.gone("sc", "123", 0) and slurm.gone("sc", "123", 0)
    assert not slurm.gone("other", "123", 0)
    assert ran == ["scontrol", "squeue", "sacct", "squeue", "sacct"]
