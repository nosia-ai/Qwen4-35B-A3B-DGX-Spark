#!/usr/bin/env python3
"""Validate a local Qwen4-35B-A3B-FP8 checkpoint against the pinned official release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

# Git LFS SHA-256 OIDs from the Hub's files metadata at 4d35041fcd017a5608bd83bb65388757919d029c.
SHARDS = {
    "model-00001-of-00033.safetensors": "590b39795890b183ec2611a98426cb940769ab4ed0ec99d37c1483dc93250554",
    "model-00002-of-00033.safetensors": "1b259768572b67f4d552398fd02d9392c6b97541473bcac720cdfd80357d8a0d",
    "model-00003-of-00033.safetensors": "7232efe5ad1b509f5395b4161fb53de238432e35c72b0e97ff441ccac0840053",
    "model-00004-of-00033.safetensors": "4edb8b804706f1c2c079846688cdeb317cbd71517e5f66626a48f4e31899f3ca",
    "model-00005-of-00033.safetensors": "2f7cf2fbc45bb3a070e7a1fe06d351485a2ce24078a211986a6af3b68989aa1b",
    "model-00006-of-00033.safetensors": "65b02d642526b9c88498b226e6fe268ad28013e8885ed325847d1e49e758376d",
    "model-00007-of-00033.safetensors": "14c77631d60cf2bbcf18de77ed508943194b52a5653a3f1777d02fce7002f95f",
    "model-00008-of-00033.safetensors": "0c1f67f91b7427f3302d025fb83e82e06664c39dec09d894b2ac0014b78611a3",
    "model-00009-of-00033.safetensors": "f4e6292823969e6255073f9d4512ee1b9730ccf5514c1bbafc4beab2f39dbba6",
    "model-00010-of-00033.safetensors": "25bca5d4e2298594af8968bea60b4ca6031c2d7f97aafb47b41636114c349d8d",
    "model-00011-of-00033.safetensors": "dcf8a4a0de7b8ec037346419730efa457c6c9af816e0e1b7793c3e2f3612e3f8",
    "model-00012-of-00033.safetensors": "0fe1c383327a46b88fb6d5b575b625a9bf25de4186c2944186655846d6c4eef0",
    "model-00013-of-00033.safetensors": "1ccd75d58b0acbbcd293bf880ff22cd9410a2af8ae8cd0c3d7e506f57b085d8c",
    "model-00014-of-00033.safetensors": "7fedd361d91743099116970af1618aed011337eab391bc9ea4910cb3a485fee5",
    "model-00015-of-00033.safetensors": "1f701e139138ea97f8d78224f15a4238906cc8bdff7a636cf98e41159eabe6cb",
    "model-00016-of-00033.safetensors": "994f5895c63e83e04094fe0d1de00d1952c5d9fcf1ed6a0aa8e2456e54868027",
    "model-00017-of-00033.safetensors": "e18e5f4039ec4a64fa876679544cddde10a9391a229a42c3f49b73f7e825d5cf",
    "model-00018-of-00033.safetensors": "c8064280afc7f6f5db62a0b440fab295143bbb733206c70c0fdcc9ba03f34d25",
    "model-00019-of-00033.safetensors": "2638b74dec33c509cc40747582221690321afc7a137ad73e23e6b603033745da",
    "model-00020-of-00033.safetensors": "a7a852d73d7f667ec5dc8134e905aefc481bcaf37c59be99cc637cd76f5a1274",
    "model-00021-of-00033.safetensors": "b274bbd769a5336ae1d0349429d559f5d3856359be3bded0ae24b6801f055fb2",
    "model-00022-of-00033.safetensors": "4688193b50b7c161d9eec8c54517f7daa780efce5e55b6d91b2943bc430de7f4",
    "model-00023-of-00033.safetensors": "c0b41f8fdcea2908d02fb919d16251b13c7a8cb8e9ed0b474a5ec5dcf855f596",
    "model-00024-of-00033.safetensors": "0f751896eeb14d9a1d2b1d5e06d5bcff6286ac2dd9c42c6f19a53184c0d1b1ab",
    "model-00025-of-00033.safetensors": "1fcc83952a05816836530bce4eb7157a4205b88bb6f98a115b2b92c5ace8c9b9",
    "model-00026-of-00033.safetensors": "eea002917b42fc5943672758014f188b0367834ae89e05c25703580045292891",
    "model-00027-of-00033.safetensors": "99c8abd88da7007b948b3f247c7376b1fb57caf6cb2c6a47ccb68589f5820180",
    "model-00028-of-00033.safetensors": "90df3470c7652c5e9afd5a9b31df9dc249fd0d5e08314d50fde5f8bda69f81f5",
    "model-00029-of-00033.safetensors": "fb4b395a1b844972323c5d23963643b5a014373f0ed5ebe0f958e6bfdd0900f5",
    "model-00030-of-00033.safetensors": "056888b2ef57e7e69a7ca0af343189f766272c7984835fb486ba40edae4ffe92",
    "model-00031-of-00033.safetensors": "6385e3652e9c88b27815a6691cbae6fec1050d811df4241acfd972b3f8a62b13",
    "model-00032-of-00033.safetensors": "7ad456cde15e2595153a58985c5fc7adc7173f0d848b1b80d83d8cb65d4c82b7",
    "model-00033-of-00033.safetensors": "bce1b59b7063c104c42f02f646120f041233cf26f05ecaf59ad9e7207a96cc4c",
}
INDEX = "model.safetensors.index.json"
# RadixArk/Qwen4-35B-A3B-Dflash2 at cb9d9b21. The verifier runs against the same mounts as the server.
DFLASH2_FILES = {
    "config.json": "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f",
    "model.safetensors": "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d",
}
# Length and SHA-256 at Qwen/Qwen4-35B-A3B-FP8 revision 4d35041f. Pinning the config checks all
# compiled dimensions and the quantization format; the index pins every tensor name and shard.
METADATA = {
    "config.json": (62190, "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f"),
    "generation_config.json": (201, "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc"),
    "preprocessor_config.json": (476, "87f21cf5bc2c54d3932ae6f9c1a7a7bae4fa08f622a78b92242ff291f1aaad3b"),
    "tokenizer-compat/tokenizer.json": (13305274, "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"),
    "tokenizer-compat/tokenizer_config.json": (8645, "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9"),
    "tokenizer-compat/chat_template.jinja": (11897, "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0"),
    INDEX: (7340981, "2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28"),
}


def read_metadata(model, name, *, served_view=False):
    size, digest = METADATA[name]
    if served_view:
        name = name.removeprefix("tokenizer-compat/")
    with (model / name).open("rb") as f:
        data = f.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{name} does not match Qwen/Qwen4-35B-A3B-FP8 @ 4d35041f")
    return data


def file_digest(f):
    digest = hashlib.sha256()
    while chunk := f.read(4 << 20):
        digest.update(chunk)
    return digest.hexdigest()


def check_drafter(directory):
    for name, expected in DFLASH2_FILES.items():
        path = directory / name
        with path.open("rb") as f:
            if file_digest(f) != expected:
                raise ValueError(f"{path}: SHA-256 does not match the pinned DFlash2 drafter")
    return f"DFlash2: config and weights SHA-256 verified in {directory}"


def shard_payload(path, expected_keys, verify_weights):
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        header_len = int.from_bytes(f.read(8), "little")
        # Safetensors bounds its JSON header to 100 MB.
        if not 2 <= header_len <= min(size - 8, 100_000_000):
            raise ValueError(f"{path.name}: incomplete or invalid safetensors header")
        try:
            tensors = json.loads(f.read(header_len))
            tensors.pop("__metadata__", None)
            end = max(t["data_offsets"][1] for t in tensors.values())
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise ValueError(f"{path.name}: invalid safetensors header") from exc
        if tensors.keys() != expected_keys or size != 8 + header_len + end:
            raise ValueError(f"{path.name}: file length or tensor names disagree with the header/index")
        if verify_weights:
            f.seek(0)
            if file_digest(f) != SHARDS[path.name]:
                raise ValueError(f"{path.name}: SHA-256 does not match the official shard")
        return end


def check(model, *, verify_weights=False, served_view=False):
    read_metadata(model, "config.json")
    missing = [s for s in SHARDS if not (model / s).is_file()]
    if missing:
        raise ValueError(f"{len(SHARDS) - len(missing)}/33 shard files present; first missing: {missing[0]}")
    for name in METADATA:
        if name not in ("config.json", INDEX):
            read_metadata(model, name, served_view=served_view)
    index = json.loads(read_metadata(model, INDEX))
    keys = {s: set() for s in SHARDS}
    for tensor, shard in index["weight_map"].items():
        keys[shard].add(tensor)
    total = sum(shard_payload(model / s, keys[s], verify_weights) for s in SHARDS)
    if total != index["metadata"]["total_size"]:
        raise ValueError("total tensor bytes disagree with the safetensors index")
    status = "SHA-256 verified" if verify_weights else "headers and lengths checked"
    return f"Qwen4 FP8: {len(SHARDS)} complete shards ({status}), {len(index['weight_map']):,} indexed tensors in {model}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, metavar="MODEL_DIR")
    parser.add_argument("--verify-weights", action="store_true", help="also read and SHA-256 verify all 33 shard payloads")
    parser.add_argument("--served-view", action="store_true", help="check the tokenizer files at the served directory root")
    parser.add_argument("--drafter", type=Path, help="also verify the local DFlash2 config and weights")
    args = parser.parse_args()
    try:
        print(check(args.model, verify_weights=args.verify_weights, served_view=args.served_view))
        if args.drafter:
            print(check_drafter(args.drafter))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        sys.exit(f"Qwen4 checkpoint at {args.model} is not ready: {exc}")
