from __future__ import annotations
import json
import os
from dataclasses import dataclass
from pathlib import Path

from .path_safety import atomic_write_bytes, canonicalize


class DirectoryCommitError(RuntimeError):
    pass


def directory_id(info: os.stat_result) -> tuple[int, int]:
    if not info.st_ino:
        raise DirectoryCommitError("cannot identify the directory during a switch")
    return info.st_dev, info.st_ino


@dataclass(frozen=True)
class SwitchIdentity:
    """Persist file IDs before a swap. Directory names can be reused after a crash."""

    original: tuple[int, int]
    staging: tuple[int, int]

    def write(self, overlay: Path) -> None:
        payload = {"original": self.original, "staging": self.staging}
        atomic_write_bytes(overlay, "commit/switch-identity.json", json.dumps(payload).encode())

    @classmethod
    def read(cls, overlay: Path) -> "SwitchIdentity | None":
        path = overlay / "commit" / "switch-identity.json"
        if not path.exists():
            return None
        try:
            canonicalize(path, must_exist=True, directory=False)
            with path.open("rb") as stream:
                payload = json.loads(stream.read(1024))
            identities = (payload["original"], payload["staging"])
            for value in identities:
                if (not isinstance(value, list) or len(value) != 2 or not value[1]
                        or any(type(item) is not int for item in value)):
                    raise ValueError("invalid directory identity")
            if identities[0] == identities[1]:
                raise ValueError("duplicate directory identities")
            return cls(tuple(identities[0]), tuple(identities[1]))
        except (TypeError, ValueError, OSError, KeyError) as exc:
            raise DirectoryCommitError("switch identities cannot be verified") from exc

    @staticmethod
    def verify(directory: Path, identity: tuple[int, int]) -> os.stat_result:
        canonicalize(directory, must_exist=True, directory=True)
        info = directory.lstat()
        if directory_id(info) != identity:
            raise DirectoryCommitError("directory changed during switch recovery")
        return info


def switch(dataset:Path,staging:Path,rollback:Path)->None:
 """Deprecated: ExportCommitCoordinator journals each rename itself.

 Production code no longer calls this helper; it is kept only for the unit test
 that documents the bare rename sequence. Anything that needs crash recovery must
 go through the commit journal instead.
 """
 if not dataset.is_dir() or not staging.is_dir() or rollback.exists():raise DirectoryCommitError('directory switch precondition failed')
 try: os.replace(dataset,rollback);os.replace(staging,dataset)
 except Exception:
  if not dataset.exists() and rollback.exists():os.replace(rollback,dataset)
  raise

def restore_rollback(dataset:Path,rollback:Path)->bool:
 """Restore the old directory only when the current dataset path is absent."""
 if dataset.exists(): return False
 if not rollback.is_dir(): raise DirectoryCommitError('rollback is unavailable')
 os.replace(rollback,dataset);return True
