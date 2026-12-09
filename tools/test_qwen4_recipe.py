#!/usr/bin/env python3
"""Offline checks for serving an hf download --local-dir checkpoint on one Spark."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
V4_IMAGE_ID = "sha256:d8505b97e5e6c0829c14a6ac9746c80ce36ea76c7ca65c2a29553bbd8b6d529d"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "scripts"))
import check_qwen4


class Qwen4Recipe(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        # The launchers read .env from their own directory. Keep the operator's active profile out of these fixtures.
        self.recipe = self.home / "recipe"
        shutil.copytree(ROOT / "scripts", self.recipe / "scripts", ignore=shutil.ignore_patterns("local.sh", "__pycache__"))
        for launcher in ("start.sh", "stop.sh"):
            shutil.copy2(ROOT / launcher, self.recipe)
        (self.recipe / "patches").symlink_to(ROOT / "patches", target_is_directory=True)
        self.model = self.home / "models/hf/Qwen4-35B-A3B-FP8"
        self.model.mkdir(parents=True)
        docker = self.home / "docker"
        docker.write_text('#!/bin/sh\necho "$*" >> "$HOME/docker.calls"\nexit 1\n')
        docker.chmod(0o755)
        self.env = {"HOME": str(self.home), "PATH": f"{self.home}:{os.environ['PATH']}"}

    def run_script(self, *args, **env):
        return subprocess.run(args, cwd=self.recipe, env={**self.env, **env}, text=True,
                              capture_output=True, timeout=30)

    def install_drafter_fixture(self):
        snapshot = (self.home / ".cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-Dflash2"
                    / "snapshots/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7")
        snapshot.mkdir(parents=True)
        for name in ("config.json", "model.safetensors"):
            (snapshot / name).write_bytes(b"fixture")

    def test_clean_checkout_launches_v4_and_respects_explicit_fallbacks(self):
        self.install_drafter_fixture()
        v4 = V4_IMAGE_ID
        base = "tensorfold-qwen4-a3b-nvfp4-dflash2:v1.2.7-93a2e93"
        for args, env, image, lanes, context in (
            ([], {}, v4, 4, 524288),
            ([], {"NOSIA_V4_IMAGE": ""}, base, 4, 524288),
            ([], {"IMAGE": "custom:tag"}, "custom:tag", 4, 524288),
            (["--parallel=2", "--context=1048576"], {}, base, 2, 1048576),
            ([], {"QWEN4_PROFILE": "dflash2-1m"}, base, 2, 1048576),
        ):
            with self.subTest(args=args, env=env):
                result = self.run_script("bash", "start.sh", "restart", *args, DRY_RUN="1", **env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("[dry-run]\n", result.stdout)
                command = result.stdout.split("[dry-run]\n", 1)[1].split()
                self.assertIn(image, command)
                self.assertIn(f"{lanes} at once · {context}-token window · fp8 KV", result.stdout)
                self.assertIn("--drafter /drafter", result.stdout)
                self.assertIn("--port 8888", result.stdout)
                self.assertEqual("TF_FLASHNEXT_DFLASH_MARLIN=1" in command, image == v4)
                self.assertEqual("--prompt-cache-gib 17.4" in result.stdout, image == v4)
                self.assertEqual("/nosia-v4/" in result.stdout, image == v4)
                self.assertEqual("TF_FLASHNEXT_PROMPT_FP4_TC=2" in command, lanes == 4)
                if image == v4:
                    self.assertIn("TF_FLASHNEXT_SHARED_SIDE=1", command)
                    self.assertNotIn("TF_FLASHNEXT_PREFILL_NVFP4_LT=1", command)
                    self.assertNotIn("scripts/prepare.sh would run now", result.stdout)

    def test_missing_default_v4_image_reports_how_to_load_it_before_restart(self):
        self.install_drafter_fixture()
        (self.model / "config.json").write_text("{}")
        result = self.run_script("bash", "start.sh", "restart")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("docker pull ghcr.io/nosia-ai/qwen4-tensorfold:v4", result.stderr)
        self.assertIn("docker image load", result.stderr)
        calls = (self.home / "docker.calls").read_text().splitlines()
        self.assertFalse(any(c.startswith(("build ", "pull ", "stop ", "rm ", "run -d ")) for c in calls))

    def test_dry_run_can_preview_dflash2_before_downloading_the_drafter(self):
        result = self.run_script("bash", "start.sh", DRY_RUN="1", QWEN4_PROFILE="dflash2-1m")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("DFLASH2_DIR", result.stderr)
        self.assertIn("--drafter /drafter", result.stdout)
        self.assertFalse((self.home / ".cache/huggingface/hub").exists())

    def test_flat_download_and_server_defaults(self):
        r = self.run_script("bash", "-ec", 'source scripts/config.sh; '
                            'printf "%s\\n" "$MODEL_ID" "$MODEL_DIR" "$CONTAINER_NAME" "$PORT" "$GEOMETRY" "$TF_FLASHNEXT_DENSE_MXFP8"')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.splitlines(), [
            "Qwen/Qwen4-35B-A3B-FP8", str(self.model), "qwen4-35b-a3b-tf", "8888", "qwen4-35b-a3b", "1"])

    def test_default_tuning_and_explicit_overrides(self):
        settings = ('source scripts/config.sh; printf "%s\\n" "$CONTEXT $PARALLEL $KV_DTYPE $PORT" '
                    '"$TF_FLASHNEXT_DENSE_MXFP8 $TF_FLASHNEXT_QSA_TC $TF_FLASHNEXT_GDN_WY" '
                    '"$TF_FLASHNEXT_CHUNK ${TF_FLASHNEXT_CHUNK_SOLO:-}"')
        defaults = ["524288 4 fp8 8888", "1 1 1", "3072 8192"]
        for overrides, expected in (({}, defaults), ({"CHECKPOINT": "fp8", "QWEN4_PROFILE": "fast-1m"},
                                                    ["1048576 2 fp8 8888", "1 1 1", "3072 8192"]),
                                    ({"PARALLEL": "1", "CONTEXT": "65536", "TF_FLASHNEXT_DENSE_MXFP8": "0",
                                      "TF_FLASHNEXT_CHUNK": "12288", "PORT": "9000"}, ["65536 1 fp8 9000", "0 1 1", "12288 12288"]),
                                    ({"TF_FLASHNEXT_CHUNK_SOLO": "4096"}, ["524288 4 fp8 8888", "1 1 1", "3072 4096"])):
            with self.subTest(overrides=overrides):
                r = self.run_script("bash", "-ec", settings, **overrides)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(r.stdout.splitlines(), expected)

    def test_unsupported_checkpoints_fail_before_prepare_or_restart(self):
        for key, value in (("CHECKPOINT", "nvfp4"), ("CHECKPOINT", "int4"), ("ABLIT", "1"),
                           ("MODEL_ID", "other/model"), ("MODEL_REVISION", "main"), ("QWEN4_PROFILE", "typo")):
            for args in (("scripts/prepare.sh",), ("start.sh", "restart")):
                with self.subTest(setting=(key, value), command=args):
                    r = self.run_script("bash", *args, **{key: value})
                    self.assertNotEqual(r.returncode, 0)
                    self.assertIn(key, r.stderr)
                    self.assertFalse((self.home / "docker.calls").exists())

    def test_nvfp4_profile_has_its_own_image_and_uses_the_same_checkpoint_and_windows(self):
        settings = ('source scripts/config.sh; printf "%s\\n" "$IMAGE" "$(image_hash)" '
                    '"$MODEL_ID@$MODEL_REVISION" "$MODEL_DIR" "$PORT $CONTEXT $PARALLEL $KV_DTYPE $THINKING $DRAFTS" "$QUANT_LABEL"')
        reference = self.run_script("bash", "-ec", settings, QWEN4_PROFILE="fast-1m")
        fast = self.run_script("bash", "-ec", settings, QWEN4_PROFILE="nvfp4-1m")
        for result in (reference, fast):
            self.assertEqual(result.returncode, 0, result.stderr)
        ref, candidate = reference.stdout.splitlines(), fast.stdout.splitlines()
        self.assertNotEqual(ref[0], candidate[0])
        self.assertNotEqual(ref[1], candidate[1])
        self.assertEqual(ref[2:5], candidate[2:5])
        self.assertEqual(candidate[4], "8888 1048576 2 fp8 1 1")
        self.assertIn("NVFP4", candidate[5])
        self.assertNotIn("NVFP4", ref[5])

    def test_nvfp4_attention_setting_is_checked_before_restart(self):
        for profile, mode in (("fast-1m", "both"), ("nvfp4-1m", "typo")):
            with self.subTest(profile=profile, mode=mode):
                result = self.run_script("bash", "start.sh", "restart", QWEN4_PROFILE=profile,
                                         TF_FLASHNEXT_NVFP4_ATTENTION=mode)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("TF_FLASHNEXT_NVFP4_ATTENTION", result.stderr)
                self.assertFalse((self.home / "docker.calls").exists())

    def test_fp8_dflash2_c8_uses_official_experts_bf16_kv_and_eight_lanes(self):
        settings = ('source scripts/config.sh; printf "%s\\n" "$MODEL_ID@$MODEL_REVISION" '
                    '"$IMAGE" "$DRAFT_KIND" "$DFLASH2_DIR" "$PORT $CONTEXT $PARALLEL $KV_DTYPE" '
                    '"$QUANT_LABEL" "${RECIPE_PATCHES[@]##*/}"')
        profile = {"QWEN4_PROFILE": "fp8-dflash2-c8"}
        r = self.run_script("bash", "-euc", settings, **profile)
        self.assertEqual(r.returncode, 0, r.stderr)
        model, image, draft, drafter_dir, geometry, precision, *patches = r.stdout.splitlines()
        self.assertEqual(model, "Qwen/Qwen4-35B-A3B-FP8@4d35041fcd017a5608bd83bb65388757919d029c")
        self.assertIn("fp8-dflash2", image)
        self.assertEqual(draft, "DFlash2")
        self.assertTrue(drafter_dir.endswith("snapshots/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"))
        self.assertEqual(geometry, "8888 147456 8 bf16")
        self.assertIn("block-128 FP8 experts", precision)
        self.assertIn("0021-qwen4-dflash2.patch", patches)
        self.assertFalse(any(p.startswith(("0018-", "0019-", "0020-", "0023-")) for p in patches))
        custom = self.run_script("bash", "-euc", settings, CONTEXT="65536", PARALLEL="4", **profile)
        self.assertEqual(custom.returncode, 0, custom.stderr)
        self.assertEqual(custom.stdout.splitlines()[4], "8888 65536 4 bf16")
        bad = self.run_script("bash", "start.sh", "restart", TF_FLASHNEXT_NVFP4_ATTENTION="both", **profile)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("TF_FLASHNEXT_NVFP4_ATTENTION", bad.stderr)
        self.assertFalse((self.home / "docker.calls").exists())

    def test_fp8_mtp_c8_keeps_the_checkpoint_projections_and_scores_the_full_prompt(self):
        env = {"QWEN4_PROFILE": "fp8-mtp-c8"}
        settings = ('source scripts/config.sh; printf "%s\\n" "$IMAGE" "$DRAFT_KIND" '
                    '"$PORT $CONTEXT $PARALLEL $KV_DTYPE" "$TF_FLASHNEXT_DENSE_MXFP8 $TF_FLASHNEXT_ATTN_LANES" '
                    '"$QUANT_LABEL" "${RECIPE_PATCHES[@]##*/}"')
        r = self.run_script("bash", "-euc", settings, **env)
        self.assertEqual(r.returncode, 0, r.stderr)
        image, draft, geometry, precision, label, *patches = r.stdout.splitlines()
        self.assertIn("fp8-mtp-c8", image)
        self.assertEqual(draft, "MTP")
        self.assertEqual(geometry, "8888 147456 8 bf16")
        self.assertEqual(precision, "0 1")
        self.assertIn("checkpoint BF16 projections", label)
        self.assertIn("0022-flashnext-prompt-logprobs.patch", patches)
        self.assertFalse(any(p.startswith(("0018-", "0020-", "0023-")) for p in patches))
        launch = self.run_script("bash", "start.sh", DRY_RUN="1", **env)
        self.assertEqual(launch.returncode, 0, launch.stderr)
        self.assertIn("--parallel 8", launch.stdout)
        self.assertNotIn("/drafter", launch.stdout)
        self.assertIn("needs ~94", launch.stdout + launch.stderr)

    def test_dflash2_profile_uses_read_only_drafter_files_and_the_same_target(self):
        blob_dir = self.home / 'draft blobs, "local"'
        snapshot = self.home / "draft snapshot"
        blob_dir.mkdir()
        snapshot.mkdir()
        names = ("config.json", "model.safetensors")
        for name in names:
            (blob_dir / name).write_bytes(b"fixture")
            (snapshot / name).symlink_to(blob_dir / name)
        settings = ('source scripts/config.sh; source scripts/qwen4-model.sh; '
                    'printf "%s\\n" "$IMAGE" "$MODEL_DIR" "${MODEL_MOUNTS[@]}"')
        env = dict(QWEN4_PROFILE="dflash2-1m", DFLASH2_DIR=str(snapshot))
        r = self.run_script("bash", "-eu", "-c", settings, **env)
        self.assertEqual(r.returncode, 0, r.stderr)
        image, target, *mounts = r.stdout.splitlines()
        self.assertIn("dflash2", image)
        self.assertEqual(target, str(self.model))
        fields = [next(csv.reader([m])) for m in mounts[1::2]]
        self.assertEqual(fields, [["type=bind", f"src={self.model}", "dst=/weights", "readonly"]] + [
            ["type=bind", f"src={blob_dir / name}", f"dst=/drafter/{name}", "readonly"] for name in names])
        verify = self.run_script("bash", "-ec",
                                 "source scripts/config.sh; source scripts/qwen4-model.sh; qwen4_check_mounted", **env)
        self.assertNotEqual(verify.returncode, 0)  # the Docker stub rejects the check
        self.assertIn("--served-view /tmp/qwen4-model --drafter /drafter", (self.home / "docker.calls").read_text())
        r = self.run_script("bash", "start.sh", "restart", DRY_RUN="1", **env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--drafter /drafter", r.stdout)
        self.assertIn("2 at once · 1048576-token window", r.stdout)
        self.assertIn("--port 8888", r.stdout)
        r = self.run_script("bash", "start.sh", DRY_RUN="1", DRAFTS="0", **env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--no-drafts", r.stdout)
        self.assertNotIn("/drafter", r.stdout)

    def test_dflash2_1m_builds_the_target_prompt_scorer(self):
        result = self.run_script("bash", "-euc", 'source scripts/config.sh; printf "%s\\n" "${RECIPE_PATCHES[@]##*/}"',
                                 QWEN4_PROFILE="dflash2-1m")
        self.assertEqual(result.returncode, 0, result.stderr)
        patches = result.stdout.splitlines()
        self.assertIn("0021-qwen4-dflash2.patch", patches)
        self.assertEqual(patches.count("0022-flashnext-prompt-logprobs.patch"), 1)

    def test_dflash2_enables_raw_prompt_replay(self):
        settings = ('source scripts/config.sh; printf "%s\\n" "${TF_FLASHNEXT_RAW_TAIL:-unset}" '
                    '"${RECIPE_PATCHES[@]##*/}"')
        result = self.run_script("bash", "-euc", settings, QWEN4_PROFILE="dflash2-1m")
        self.assertEqual(result.returncode, 0, result.stderr)
        enabled, *patches = result.stdout.splitlines()
        self.assertEqual(enabled, "1")
        self.assertEqual(patches.count("0023-qwen4-raw-prompt-replay.patch"), 1)
        result = self.run_script("bash", "-euc", settings, QWEN4_PROFILE="dflash2-1m", TF_FLASHNEXT_RAW_TAIL="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[0], "0")
        result = self.run_script("bash", "-euc", settings, QWEN4_PROFILE="dflash2-1m", TF_FLASHNEXT_RAW_TAIL="2")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("TF_FLASHNEXT_RAW_TAIL", result.stderr)

    def test_fp4_activations_follow_the_selected_opencode_geometry(self):
        (self.recipe / ".env").write_text("QWEN4_PROFILE=dflash2-1m\nPARALLEL=4\nCONTEXT=524288\n")
        for name in ("config.json", "model.safetensors"):
            (self.home / name).write_bytes(b"fixture")
        for args, env, expected in (
            ([], {}, "2"),
            ([], {"TF_FLASHNEXT_PROMPT_FP4_TC": "0"}, "0"),
            ([], {"TF_FLASHNEXT_PROMPT_FP4_TC": "1"}, "1"),
            (["--prompt-precision=bf16"], {}, None),
            (["--parallel=2"], {}, None),
            (["--context", "262144"], {}, None),
            (["--context", "1048576", "--parallel", "2"], {}, None),
            ([], {"CONTEXT": "1048576", "PARALLEL": "2"}, None),
            (["--kv-cache=bf16"], {}, None),
            ([], {"QWEN4_PROFILE": "fast-1m"}, None),
        ):
            with self.subTest(args=args, env=env):
                result = self.run_script("bash", "start.sh", *args, DRY_RUN="1", DFLASH2_DIR=str(self.home), **env)
                self.assertEqual(result.returncode, 0, result.stderr)
                settings = [word for word in result.stdout.split() if word.startswith("TF_FLASHNEXT_PROMPT_FP4_TC=")]
                self.assertEqual(settings, [] if expected is None else [f"TF_FLASHNEXT_PROMPT_FP4_TC={expected}"])

    def test_dflash2_missing_drafter_fails_before_replacing_a_server(self):
        (self.model / "config.json").write_text("{}")
        r = self.run_script("bash", "start.sh", "restart", QWEN4_PROFILE="dflash2-1m", PREPARE="0")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("DFLASH2_DIR", r.stderr)
        self.assertIn("cb9d9b21", r.stderr)
        self.assertFalse((self.home / "docker.calls").exists())

    def test_dflash2_validates_both_digests_even_for_same_size_files(self):
        files = {"config.json": b"{}", "model.safetensors": b"weight"}
        digests = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
        for name, data in files.items():
            (self.home / name).write_bytes(data)
        with mock.patch.dict(check_qwen4.DFLASH2_FILES, digests, clear=True):
            self.assertIn("SHA-256", check_qwen4.check_drafter(self.home))
            for name, data in files.items():
                with self.subTest(name=name):
                    (self.home / name).write_bytes(b"x" * len(data))
                    with self.assertRaisesRegex(ValueError, name + ".*SHA-256"):
                        check_qwen4.check_drafter(self.home)
                    (self.home / name).write_bytes(data)

    def test_proposal_defaults_and_explicit_overrides(self):
        settings = 'source scripts/config.sh; echo "${TF_FLASHNEXT_DRAFT_RANKED:-0} ${TF_FLASHNEXT_NVFP4_SMALL_OUT:-0}"'
        fast = {"QWEN4_PROFILE": "nvfp4-1m"}
        c8 = {"QWEN4_PROFILE": "fp8-mtp-c8"}
        for env, expected in (({}, "32768 1"), ({"QWEN4_PROFILE": "fast-1m"}, "0 0"), (fast, "32768 1"),
                              ({**fast, "TF_FLASHNEXT_DRAFT_RANKED": "0"}, "0 1"),
                              ({**fast, "TF_FLASHNEXT_NVFP4_SMALL_OUT": "0"}, "32768 0"),
                              ({**fast, "TF_FLASHNEXT_NVFP4_ATTENTION": "input"}, "0 0"),
                              (c8, "0 0"), ({**c8, "TF_FLASHNEXT_DRAFT_RANKED": "32768"}, "32768 0")):
            with self.subTest(env=env):
                result = self.run_script("bash", "-ec", settings, **env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), expected)

    def test_unsupported_decode_settings_are_refused_before_restart(self):
        for profile, key, value in (("fast-1m", "TF_FLASHNEXT_DRAFT_RANKED", "32768"),
                                    ("nvfp4-1m", "TF_FLASHNEXT_DRAFT_RANKED", "16384"),
                                    ("fast-1m", "TF_FLASHNEXT_NVFP4_SMALL_OUT", "1"),
                                    ("nvfp4-1m", "TF_FLASHNEXT_NVFP4_SMALL_OUT", "2")):
            with self.subTest(profile=profile, key=key, value=value):
                result = self.run_script("bash", "start.sh", "restart", QWEN4_PROFILE=profile, **{key: value})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(key, result.stderr)
                self.assertFalse((self.home / "docker.calls").exists())

    def test_v4_publisher_preserves_the_image_id_and_uses_the_existing_docker_login(self):
        self.run_script("git", "init", "-q").check_returncode()
        self.run_script("git", "remote", "add", "origin", "git@github.com:Example-Org/recipe.git").check_returncode()
        (self.home / "docker").write_text("""#!/bin/sh
echo "$*" >> "$HOME/docker.calls"
case "$1" in
  image) [ "$2" = inspect ] ;;
  tag) [ "$2" = "$TEST_ID" ] ;;
  push) [ "$DOCKER_CONFIG" = "$HOME/previous-login" ] ;;
  *) exit 2 ;;
esac
""")
        for args, env, target in (
            ((), {}, "ghcr.io/example-org/qwen4-tensorfold:v4"),
            (("--v4",), {"GHCR_IMAGE": "ghcr.io/custom/engine", "IMAGE": "base:v3",
                         "NOSIA_V4_IMAGE": ""}, "ghcr.io/custom/engine:v4"),
        ):
            with self.subTest(target=target):
                calls = self.home / "docker.calls"
                calls.write_text("")
                result = self.run_script("bash", "scripts/publish-image.sh", *args, **env,
                                         TEST_ID=V4_IMAGE_ID, DOCKER_CONFIG=str(self.home / "previous-login"))
                self.assertEqual(result.returncode, 0, result.stderr)
                actions = [c for c in calls.read_text().splitlines() if not c.startswith("image inspect ")]
                self.assertEqual(actions, [f"tag {V4_IMAGE_ID} {target}", f"push {target}"])

    def test_v4_publisher_does_not_substitute_a_base_image_if_the_pin_is_missing(self):
        result = self.run_script("bash", "scripts/publish-image.sh", "--v4", GHCR_IMAGE="ghcr.io/test/engine")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(V4_IMAGE_ID, result.stderr)
        calls = (self.home / "docker.calls").read_text().splitlines()
        self.assertFalse(any(c.startswith(("build ", "push ")) for c in calls))

    def test_publisher_infers_a_destination_only_from_a_github_origin(self):
        self.run_script("git", "init", "-q").check_returncode()
        self.run_script("git", "remote", "add", "origin", "https://example.test/mirror/github.com/org/repo").check_returncode()
        result = self.run_script("bash", "scripts/publish-image.sh", "--v4")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("origin", result.stderr)
        self.assertFalse((self.home / "docker.calls").exists())

    def test_v4_push_failure_cleans_up_token_login_and_reports_failure(self):
        (self.home / "docker").write_text("""#!/bin/sh
case "$1" in
  image|tag) exit 0 ;;
  login) read -r password && [ "$password" = "$GHCR_TOKEN" ] || exit 1
         echo "$DOCKER_CONFIG" > "$HOME/login-dir" ;;
  push) [ "$DOCKER_CONFIG" = "$(cat "$HOME/login-dir")" ] || exit 1
        exit 23 ;;
  *) exit 1 ;;
esac
""")
        result = self.run_script("bash", "scripts/publish-image.sh", "--v4", GHCR_IMAGE="ghcr.io/test/engine",
                                 GHCR_TOKEN="fixture-token", GHCR_USER="test")
        self.assertEqual(result.returncode, 23, result.stderr)
        self.assertFalse(Path((self.home / "login-dir").read_text().strip()).exists())
        self.assertNotIn("Done", result.stdout)
        self.assertNotIn("fixture-token", result.stdout + result.stderr)

    def test_publishing_nvfp4_keeps_latest_for_reference_precision(self):
        (self.home / "docker").write_text("""#!/bin/sh
case "$*" in
  *tf.patches*) echo "$TEST_HASH" ;;
  *tf.kernels*) echo embedded ;;
  "push "*) echo "$2" >> "$HOME/tags" ;;
esac
""")
        for profile, args, alias in (("", (), "latest"), ("fast-1m", ("--source-image",), "latest"),
                                     ("nvfp4-1m", (), "nvfp4-1m"), ("dflash2-1m", (), "dflash2-1m")):
            with self.subTest(profile=profile):
                settings = self.run_script("bash", "-ec", "source scripts/config.sh --source-image; image_hash", QWEN4_PROFILE=profile)
                self.assertEqual(settings.returncode, 0, settings.stderr)
                tags = self.home / "tags"
                tags.write_text("")
                result = self.run_script("bash", "scripts/publish-image.sh", *args, QWEN4_PROFILE=profile,
                                         REPO_URL="https://example.test/recipe", GHCR_IMAGE="ghcr.io/test/qwen4",
                                         GHCR_TOKEN="test", GHCR_USER="test", TEST_HASH=settings.stdout.strip())
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(tags.read_text().splitlines(),
                                 [f"ghcr.io/test/qwen4:v1.2.7-93a2e93-{settings.stdout.strip()}", f"ghcr.io/test/qwen4:{alias}"])

    def test_custom_image_must_match_requested_precision_before_stopping(self):
        (self.model / "config.json").write_text("{}")
        (self.home / "docker").write_text("""#!/bin/sh
echo "$*" >> "$HOME/docker.calls"
case "$*" in
  *tf.kernels*) echo embedded ;;
  *tf.geometry*) echo qwen4-35b-a3b ;;
  *tf.qwen4.profile*) echo "$TEST_IMAGE_PROFILE" ;;
esac
""")
        for profile, image_profile in (("nvfp4-1m", ""), ("fast-1m", "nvfp4-1m")):
            with self.subTest(profile=profile):
                result = self.run_script("bash", "start.sh", "restart", PREPARE="0", IMAGE="custom:tag",
                                         QWEN4_PROFILE=profile, TEST_IMAGE_PROFILE=image_profile)
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertIn("image profile", result.stderr)
                calls = (self.home / "docker.calls").read_text().splitlines()
                self.assertFalse(any(c.startswith(("stop ", "rm ", "run -d ")) for c in calls))

    def test_partial_download_refused_before_restart(self):
        r = self.run_script("bash", "start.sh", "restart", PREPARE="0", MODEL_DIR=str(self.model))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("config.json", r.stderr)
        self.assertFalse((self.home / "docker.calls").exists())
        self.assertFalse((self.home / ".cache/huggingface/hub").exists())

    def test_bad_container_view_blocks_prepare_and_restart(self):
        # A local path may resolve on the host while the shard it links to is outside /weights.
        (self.model / "config.json").write_text("{}")
        image_hash = self.run_script("bash", "-ec", "source scripts/config.sh; image_hash", QWEN4_PROFILE="fast-1m").stdout.strip()
        (self.home / "docker").write_text("""#!/bin/sh
echo "$*" >> "$HOME/docker.calls"
case "$1" in
  info) if [ "$2" = "-f" ]; then echo "$HOME"; else echo nvidia; fi ;;
  image) case "$*" in
    *tf.patches*) echo "$TEST_HASH";; *tf.kernels*) echo embedded;; *tf.geometry*) echo qwen4-35b-a3b;;
  esac ;;
  inspect) echo true ;;
  run) case "$*" in *--served-view*) echo "shard unreachable inside /weights" >&2; exit 1;; esac ;;
esac
""")
        for args in (("scripts/prepare.sh",), ("start.sh", "restart")):
            with self.subTest(args=args):
                r = self.run_script("bash", *args, QWEN4_PROFILE="fast-1m", PREPARE="0", MEM_FLOOR_GIB="0", TEST_HASH=image_hash)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("shard unreachable inside /weights", r.stderr)
                self.assertFalse((self.home / ".local/state/qwen4-35b-a3b-tf/prepared").exists())
                calls = (self.home / "docker.calls").read_text().splitlines()
                self.assertFalse(any(c.startswith(("stop ", "rm ", "run -d ")) for c in calls))

    def test_hub_mount_keeps_blobs_and_quotes_the_host_path(self):
        cache = self.home / 'my cache, "local"'
        snapshot = cache / "snapshots/4d35041f"
        (cache / "blobs").mkdir(parents=True)
        snapshot.mkdir(parents=True)
        r = self.run_script("bash", "-ec", 'source scripts/config.sh; source scripts/qwen4-model.sh; '
                            'printf "%s\\n" "${MODEL_MOUNTS[1]}" "${QWEN4_VIEW_ARGS[-2]}"',
                            MODEL_DIR=str(snapshot), QWEN4_PROFILE="fast-1m")
        self.assertEqual(r.returncode, 0, r.stderr)
        mount, src = r.stdout.splitlines()
        self.assertEqual(next(csv.reader([mount])), ["type=bind", f"src={cache}", "dst=/weights", "readonly"])
        self.assertEqual(src, "/weights/snapshots/4d35041f")

    def make_checkpoint(self):
        for name in check_qwen4.METADATA:
            path = self.model / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}")
        weights = {}
        shard_digests = {}
        for i in range(1, 34):
            name = f"model-{i:05d}-of-00033.safetensors"
            key = f"tensor_{i}"
            weights[key] = name
            header = json.dumps({key: {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}).encode()
            shard = self.model / name
            shard.write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
            shard_digests[name] = hashlib.sha256(shard.read_bytes()).hexdigest()
        index = {"metadata": {"total_size": 132}, "weight_map": weights}
        (self.model / "model.safetensors.index.json").write_text(json.dumps(index))
        # Pin the tiny fixture's metadata just as the real validator pins the official files.
        metadata = {}
        for name in check_qwen4.METADATA:
            data = (self.model / name).read_bytes()
            metadata[name] = len(data), hashlib.sha256(data).hexdigest()
        patch_metadata = mock.patch.dict(check_qwen4.METADATA, metadata)
        patch_metadata.start()
        self.addCleanup(patch_metadata.stop)
        return shard_digests

    def test_detects_truncated_shard_with_nonzero_length(self):
        self.make_checkpoint()
        self.assertIn("33 complete shards", check_qwen4.check(self.model))
        shard = self.model / "model-00033-of-00033.safetensors"
        shard.write_bytes(shard.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, shard.name):
            check_qwen4.check(self.model)
        (self.model / "tokenizer-compat/tokenizer.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "tokenizer-compat/tokenizer.json"):
            check_qwen4.check(self.model)

    def test_full_check_catches_a_changed_weight_with_intact_header_and_length(self):
        digests = self.make_checkpoint()
        with mock.patch.object(check_qwen4, "SHARDS", digests):
            self.assertIn("SHA-256 verified", check_qwen4.check(self.model, verify_weights=True))
            name = "model-00012-of-00033.safetensors"
            with (self.model / name).open("r+b") as f:
                f.seek(-1, os.SEEK_END)
                f.write(b"x")
            self.assertIn("33 complete shards", check_qwen4.check(self.model))
            with self.assertRaisesRegex(ValueError, name + ".*SHA-256"):
                check_qwen4.check(self.model, verify_weights=True)

    def test_served_view_checks_the_tokenizer_that_the_engine_will_open(self):
        self.make_checkpoint()
        for path in (self.model / "tokenizer-compat").iterdir():
            (self.model / path.name).symlink_to(path)
        self.assertIn("33 complete shards", check_qwen4.check(self.model, served_view=True))
        root_tokenizer = self.model / "tokenizer.json"
        root_tokenizer.unlink()
        root_tokenizer.write_text("[]")
        self.assertIn("33 complete shards", check_qwen4.check(self.model))
        with self.assertRaisesRegex(ValueError, "tokenizer.json"):
            check_qwen4.check(self.model, served_view=True)

    def test_verify_weights_requires_a_model(self):
        r = self.run_script("bash", "scripts/prepare.sh", "--verify-weights", "--image-only")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("omit --image-only", r.stderr)
        self.assertFalse((self.home / "docker.calls").exists())

    def test_fast_1m_full_native_window_with_two_fixed_streams(self):
        for args, env in (((), {}), (("--context=1048576",), {}),
                          (("--context", "1048576"), {})):
            with self.subTest(args=args):
                r = self.run_script("bash", "start.sh", *args, QWEN4_PROFILE="fast-1m", DRY_RUN="1", **env)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn("2 at once · 1048576-token window", r.stdout)
                self.assertIn("--port 8888", r.stdout)
                self.assertIn("tensorfold-native serve /tmp/qwen4-model --name Qwen4-35B-A3B-FP8", r.stdout)
                self.assertIn("needs ~92", r.stdout + r.stderr)

    def test_native_window_limit(self):
        for args, env in (((), {"CONTEXT": "1048577"}), (("--context", "1048577"), {}), (("--context=1048577",), {})):
            with self.subTest(args=args, env=env):
                r = self.run_script("bash", "start.sh", "restart", *args, **env)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("1048576", r.stderr)
                self.assertFalse((self.home / "docker.calls").exists())
        for args in (("--context", "0"), ("--context=",), ("--context", "18446744073709551617")):
            with self.subTest(args=args):
                r = self.run_script("bash", "start.sh", *args, DRY_RUN="1")
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("context", r.stderr.lower())

    def test_auto_parallel_uses_one_window_for_preflight_and_keeps_native_auto(self):
        self.install_drafter_fixture()
        for args, expected in (((), 70), (("--parallel", "3"), 86)):
            with self.subTest(args=args):
                r = self.run_script("bash", "start.sh", *args, PARALLEL="auto", PREPARE="0", DRY_RUN="1")
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn("--parallel auto", r.stdout)
                self.assertIn("3 at once" if args else "up to 8 streams (auto)", r.stdout)
                self.assertIn(f"needs ~{expected}", r.stdout + r.stderr)
        r = self.run_script("bash", "-euc", "source scripts/config.sh; mem_need_gib", PARALLEL="auto")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "70")

    def test_low_memory_message_gives_the_one_stream_budget(self):
        self.install_drafter_fixture()
        awk = self.home / "awk"
        awk.write_text('#!/bin/sh\ncase "$1" in *MemAvailable*) echo 19;; *) exec /usr/bin/awk "$@";; esac\n')
        awk.chmod(0o755)
        r = self.run_script("bash", "start.sh", PREPARE="0", DRY_RUN="1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("needs ~94", r.stderr)
        self.assertIn("one stream needs ~70 GiB", r.stderr)


if __name__ == "__main__":
    unittest.main()
