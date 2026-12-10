"""Check the shipped Nix agent, not a reconstruction of its assembly recipe."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import tomllib


package, project, inputs_file = map(Path, sys.argv[1:])
inputs = json.loads(inputs_file.read_text())
entries = tomllib.loads(project.read_text())["project"]["scripts"]
command_map = json.loads((package / "command-map.json").read_text())
assert command_map["commands"].keys() == entries.keys()
assert {p.name for p in (package / "bin").iterdir()} == entries.keys() | {"hermes-managed-worker"}

repo = package / inputs["repo"]
for name, source in inputs["resources"].items():
    resource = repo / name
    assert resource.is_symlink(), resource
    assert resource.samefile(source), (resource, source)
for name, key in (("tui", "HERMES_TUI_DIR"), ("web", "HERMES_WEB_DIST"), ("webapp", "HERMES_WEBAPP_DIST")):
    resource = Path(command_map["env"][key])
    assert resource.is_symlink(), resource
    assert resource.samefile(inputs["frontends"][name])
assert not (repo / "run_agent.py").exists(), "installed Python code must not be copied"
assert not list(repo.glob("*.dist-info")), "Nix keeps the uv2nix wheel's metadata"
assert command_map["env"]["HERMES_PYTHON"] == inputs["python"]
assert command_map["env"]["HERMES_INSTALL_ROOT"] == str(repo)
stamp = json.loads((repo / "install-stamp.json").read_text())
assert stamp["pmRuntime"] == inputs["pm_runtime"]
assert (Path(inputs["pm_runtime"]) / "pm-runtime.json").is_file()

# Observe the environment the *actual wrapper* hands Python and import its
# declared entrypoint, without starting an LLM session. The legacy run_agent
# entrypoint does not parse --help and swallows initialization errors, so its
# exit status alone is not an import check. No parsing makeWrapper's shell text.
with tempfile.TemporaryDirectory() as temporary:
    home = Path(temporary)
    probe = home / "probe"
    probe.mkdir()
    (probe / "sitecustomize.py").write_text(
        "import importlib, json, os\n"
        "observed = dict(os.environ)\n"
        "module, function = os.environ['NIX_CHECK_ENTRY'].split(':')\n"
        "assert callable(getattr(importlib.import_module(module), function))\n"
        "print(json.dumps(observed), flush=True)\n"
        "os._exit(0)\n"
    )
    env = {"HOME": str(home), "HERMES_HOME": str(home / ".hermes"),
           "PATH": os.defpath, "LANG": "C.UTF-8", "TZ": "UTC"}
    for name, entry in entries.items():
        command = command_map["commands"][name]
        assert command["entry"] == entry
        assert Path(command["source"]).samefile(Path(inputs["command_dir"]) / name)
        executable = package / command["destination"]
        assert os.access(executable, os.X_OK), executable
        result = subprocess.run([str(executable), "--help"], cwd=home,
                                env={**env, "PYTHONPATH": str(probe), "NIX_CHECK_ENTRY": entry},
                                text=True, capture_output=True, check=True, timeout=60)
        observed = json.loads(result.stdout)
        for key, value in command_map["env"].items():
            assert observed[key] == value, (name, key, observed.get(key), value)
        assert observed["HERMES_BIN"] == str(package / "bin/hermes")
        print(f"PASS: {name} imports from a clean cwd and receives the shared environment")

    # The worker wrapper must select the packaged code even when both the
    # task directory and inherited PYTHONPATH contain an older agent package.
    old = home / "old"
    (old / "agent").mkdir(parents=True)
    (old / "agent" / "__init__.py").write_text("raise RuntimeError('wrong agent imported')\n")
    (probe / "sitecustomize.py").write_text(
        "import agent.managed_worker, agent.kanban_stop, json, os, sys\n"
        "print(json.dumps({'worker': agent.managed_worker.__file__, "
        "'transitive': agent.kanban_stop.__file__, 'cwd': os.getcwd(), "
        "'argv': sys.argv, 'env': dict(os.environ), 'python': sys.executable}), flush=True)\n"
        "os._exit(0)\n"
    )
    worker = package / "bin/hermes-managed-worker"
    result = subprocess.run([str(worker), "argument with spaces"], cwd=old,
                            env={**env, "PYTHONPATH": os.pathsep.join((str(old), str(probe))),
                                 "WORKER_CONTROL_SENTINEL": "preserved"},
                            text=True, capture_output=True, check=True, timeout=60)
    observed = json.loads(result.stdout)
    for module in ("worker", "transitive"):
        assert Path(observed[module]).is_relative_to(inputs["site_packages"]), observed
    assert observed["cwd"] == str(old)
    assert observed["argv"][-1] == "argument with spaces"
    assert observed["env"]["WORKER_CONTROL_SENTINEL"] == "preserved"
    assert Path(observed["python"]).samefile(inputs["python"])
    for key, value in command_map["env"].items():
        assert observed["env"][key] == value, (key, observed["env"].get(key), value)
    # Exercise the actual entrypoint as well; EOF is an expected bootstrap
    # failure, not a completed task or a successful worker run.
    result = subprocess.run([str(worker)], cwd=old,
                            env={**env, "PYTHONPATH": str(old)}, input="",
                            text=True, capture_output=True, timeout=60)
    frames = [json.loads(line) for line in result.stdout.splitlines()]
    assert result.returncode != 0 and [frame["type"] for frame in frames] == ["hello", "error"], frames
    # Send a complete framed bootstrap after hello, using the worker's own
    # reported identity. A bad policy must be rejected after frame validation,
    # not mistaken for EOF or a successful turn.
    process = subprocess.Popen([str(worker)], cwd=old, env={**env, "PYTHONPATH": str(old)},
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True)
    try:
        assert select.select([process.stdout], [], [], 60)[0], "worker hello timed out"
        hello = json.loads(process.stdout.readline())
        assert hello["type"] == "hello", hello
        bootstrap = {"version": 1, "home": str(home),
                     "scope": {"profile_id": str(home), "session_id": "test", "execution_id": "test",
                               "generation": 1, "pid": hello["pid"], "birth": hello["birth"],
                               "secret": "test", "epoch": "test"},
                     "policy": {"config_json": "not-json"}, "api_key": None, "text": "test",
                     "route": "test", "user_id": "test", "chat_id": "test", "turn_author": None,
                     "safe_mode": False, "ignore_user_config": False}
        stdout, stderr = process.communicate(json.dumps(bootstrap) + "\n", timeout=60)
        frames = [json.loads(line) for line in stdout.splitlines()]
        assert process.returncode != 0 and [frame["type"] for frame in frames] == ["error"], frames
        assert "JSONDecodeError" in stderr, stderr
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    print("PASS: worker imports packaged modules, preserves its environment, and rejects a bad framed policy")

    # These public interfaces parse --help without starting an agent session.
    for name in ("hermes", "hermes-acp"):
        subprocess.run([str(package / "bin" / name), "--help"], cwd=home, env=env,
                       check=True, timeout=60, stdout=subprocess.DEVNULL)
        print(f"PASS: {name} --help")

print("PASS: referenced resources, independent PM runtime, and uv2nix code placement")
