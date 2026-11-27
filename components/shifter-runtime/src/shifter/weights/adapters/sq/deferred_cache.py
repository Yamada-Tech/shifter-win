"""Publish canonical SQ cache bytes captured during CUDA materialization."""

from contextlib import contextmanager
import errno
import hashlib
import json
import os
import shutil
import time

from shifter.startup import startup_progress
from shifter.weights.adapters.native_artifact.reader import Artifact


def fingerprint_file(file):
    st = os.fstat(file.fileno()) if hasattr(file, 'fileno') else file.stat()
    return dict(size=st.st_size, mtime_ns=st.st_mtime_ns, inode=st.st_ino, device=st.st_dev)


class DeferredSqCache:
    def __init__(self, source, fingerprint, destination, writer, pending, checks,
                 adapter_version, started):
        self.source = source
        self.fingerprint = fingerprint
        self.destination = destination
        self.writer = writer
        self.pending = pending
        self.checks = checks
        self.adapter_version = adapter_version
        self.started = started

    @property
    def path(self):
        return self.writer.path

    @property
    def direct_inputs(self):
        return {oid: (width, extents) for _, oid, extents, width, _, _ in self.pending}

    def validate_source(self):
        if fingerprint_file(self.source) != self.fingerprint:
            raise ValueError('GGUF changed during cache preparation')

    @contextmanager
    def capture(self):
        """Accept consecutive canonical chunks while the native source is immutable."""
        entries = {oid: (check, prefix, tail) for check, oid, _, _, prefix, tail in self.pending}
        total = sum(prefix for _, prefix, _ in entries.values())
        written = 0
        active = None
        offset = 0
        digest = hashlib.sha256()
        with Artifact(self.path) as artifact:
            def write(oid, start, chunk):
                nonlocal written, active, offset, digest
                if written == 0:
                    startup_progress('Writing canonical weights', 0, total, unit='bytes')
                check, prefix, tail = entries[oid]
                if active is None:
                    active, offset, digest = oid, 0, hashlib.sha256()
                end = start + len(chunk)
                if active != oid or start != offset or not chunk or end > prefix:
                    raise ValueError('unexpected canonical SQ cache range')
                self.writer.write_region(oid, start, chunk)
                digest.update(chunk)
                if end == prefix:
                    digest.update(artifact.read_range(self.writer.by_id[oid].offset + prefix, tail))
                    self.checks[check]['prepared_sha256'] = digest.hexdigest()
                    del entries[oid]
                    active = None
                offset = end
                written += len(chunk)
                startup_progress('Writing canonical weights', written, total, unit='bytes')

            yield write
            if entries:
                raise ValueError('incomplete canonical SQ cache capture')

    def publish(self):
        self.validate_source()
        self.writer.finish()
        st = self.path.stat()
        receipt = dict(
            complete=True, adapter_version=self.adapter_version, identity=self.destination.name,
            validated_input_stat=self.fingerprint,
            native_stat=dict(size=st.st_size, mtime_ns=st.st_mtime_ns, inode=st.st_ino),
            objects=self.checks, preparation_seconds=time.monotonic()-self.started,
        )
        stage = self.path.parent
        with (stage/'receipt.json').open('w') as file:
            file.write(json.dumps(receipt, indent=2) + '\n')
            file.flush()
            os.fsync(file.fileno())
        try:
            os.rename(stage, self.destination)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            shutil.rmtree(stage)

    def abort(self):
        self.writer.abort()
        shutil.rmtree(self.path.parent, ignore_errors=True)
