"""Copy an immutable file extent, trying an aligned CoW clone first."""

from shifter.host.files import read_at, try_clone_extent, write_all_at

_ALIGNMENT = 4096


def _stream(source, target, start, dest, count):
    while count:
        data = read_at(source, min(count, 8 << 20), start)
        if not data:
            raise OSError('unexpected end of source extent')
        write_all_at(target, data, dest)
        start += len(data)
        dest += len(data)
        count -= len(data)


def copy_extent(source, target, start, dest, count):
    if start % _ALIGNMENT != dest % _ALIGNMENT:
        _stream(source, target, start, dest, count)
        return
    prefix = min(count, -start % _ALIGNMENT)
    _stream(source, target, start, dest, prefix)
    start += prefix
    dest += prefix
    count -= prefix
    aligned = count // _ALIGNMENT * _ALIGNMENT
    if aligned and try_clone_extent(source, target, start, dest, aligned):
        start += aligned
        dest += aligned
        count -= aligned
    _stream(source, target, start, dest, count)
