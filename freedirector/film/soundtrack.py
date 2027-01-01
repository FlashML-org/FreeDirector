# Adapted for FreeDirector. See THIRD_PARTY_NOTICES.md.
"""Mux a FreeDirector decode with verified source AAC. Optionally trim the video to a physical interval."""
import hashlib
import math
import os
import stat
import tempfile
from fractions import Fraction
from pathlib import Path

import av
import numpy as np


def _packets(container, stream):
    for p in container.demux(stream):
        if p.size:
            if p.pts is None or p.dts is None or not p.duration:
                raise ValueError("need timestamped packets with durations")
            yield p


def _stamp(p):
    return (p.pts * p.time_base, p.dts * p.time_base, p.duration * p.time_base,
            hashlib.sha256(bytes(p)).hexdigest())


def _track(c, kind):
    streams = getattr(c.streams, kind)
    if not streams:
        raise ValueError(f"no {kind} stream in {c.name}")
    s = streams[0]
    if s.start_time is None or s.duration is None:
        raise ValueError(f"missing {kind} stream timing")
    return s


def _identity(path):
    info = os.stat(path, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("expected a regular media file")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _boxes(file, start, end, kind):
    """Payload bounds of direct child boxes. Never scan inside media data."""
    while start + 8 <= end:
        file.seek(start)
        header = file.read(8)
        size = int.from_bytes(header[:4]) or end - start
        if size == 1:
            if start + 16 > end:
                raise ValueError("truncated MP4 box")
            size = int.from_bytes(file.read(8))
        if not file.tell() <= start + size <= end:
            raise ValueError("invalid MP4 box size")
        if header[4:] == kind:
            yield file.tell(), start + size
        start += size


def _restore_audio_end(path, audio_end, video_end):
    """Set the presentation end independently of the last packet in our temporary two-track MP4.

    A source edit list can end partway through the final AAC packet. Remuxing its
    unchanged payload and timestamps alone loses that boundary. Use the exact
    movie clock and leave sample tables, offsets and media data untouched.
    """
    with os.fdopen(os.open(path, os.O_RDWR | os.O_NOFOLLOW), "r+b") as file:
        def box(parent, kind):
            result, = _boxes(file, *parent, kind)
            return result

        def read(bounds, offset, length):
            start, end = bounds
            if start + offset + length > end:
                raise ValueError("truncated MP4 timing field")
            file.seek(start + offset)
            return int.from_bytes(file.read(length))

        def width(bounds):
            version = read(bounds, 0, 1)
            if version not in (0, 1):
                raise ValueError("unexpected MP4 timing version")
            return 4 if version == 0 else 8

        def set_duration(bounds, offset, value):
            size = width(bounds)
            read(bounds, offset, size)
            if value.denominator != 1 or not 0 < value < 1 << (8 * size):
                raise ValueError("cannot represent the original end on the MP4 clock")
            file.seek(bounds[0] + offset)
            file.write(int(value).to_bytes(size))

        movie = box((0, file.seek(0, os.SEEK_END)), b"moov")
        header = box(movie, b"mvhd")
        scale = read(header, 4 + 2 * width(header), 4)
        _, sound = _boxes(file, *movie, b"trak")
        handler = box(box(sound, b"mdia"), b"hdlr")
        if read(handler, 8, 4) != int.from_bytes(b"soun"):
            raise ValueError("expected the AAC track after the video")
        track = box(sound, b"tkhd")
        edits = box(box(sound, b"edts"), b"elst")
        if read(edits, 4, 4) != 1:
            raise ValueError("expected a single original AAC edit")
        set_duration(edits, 8, audio_end * scale)
        set_duration(track, 12 + 2 * width(track), audio_end * scale)
        set_duration(header, 8 + 2 * width(header), max(audio_end, video_end) * scale)


def _original_track(source, container, audio, video):
    """Prove a complete matching source grid before retaining even the last AAC packet."""
    if not container.streams.video or audio.start_time != 0:
        return False
    original = container.streams.video[0]
    if (original.start_time != 0 or original.frames != video.frames
            or original.average_rate != video.average_rate or original.duration is None
            or abs(original.duration * original.time_base - video.frames / video.average_rate) > Fraction(1, 1000)):
        return False
    if len(container.streams.audio) != 1 or len(container.streams.video) != 1:
        raise ValueError("expected one video and one original AAC track")
    # Demux separately so the audio reader still includes all priming packets.
    with av.open(str(source)) as movie:
        pts = sorted(p.pts * p.time_base for p in _packets(movie, movie.streams.video[0]) if not p.is_discard)
    if len(pts) != video.frames or any(t * video.average_rate != i for i, t in enumerate(pts)):
        raise ValueError("unaligned original video presentation grid")
    return True


def _decoded_audio(path, rate, channels, length):
    """Check the entire decoded stream, including any decoder padding beyond the edit list."""
    digest = hashlib.sha256()
    samples = end = missing = 0
    with av.open(str(path)) as movie:
        stream = _track(movie, "audio")
        if (stream.codec_context.name != "aac" or stream.rate != rate or stream.channels != channels
                or stream.time_base != Fraction(1, rate)):
            raise ValueError("original AAC format changed")
        digest.update(stream.codec_context.extradata or b"")
        digest.update(stream.codec_context.layout.name.encode())
        for frame in movie.decode(stream):
            if frame.pts is None or frame.sample_rate != rate or len(frame.layout.channels) != channels:
                raise ValueError("audio format changed or sample timestamp missing")
            pos = frame.pts * frame.time_base * rate
            if pos.denominator != 1 or pos < end:
                raise ValueError("off-grid or overlapping audio timestamps")
            pos = int(pos)
            missing += min(pos, length) - min(end, length)
            samples += frame.samples
            end = pos + frame.samples
            digest.update(f"{pos}/{frame.samples}:".encode())
            digest.update(frame.to_ndarray().tobytes())
    return samples, missing + max(0, length - end), digest.digest()


def _native_audio_end(ain, a, start, duration, lo, hi):
    """Allow a source-native AAC track to finish slightly before the source's own video end when the
    export terminates at that native video end and the shortfall is under one AAC frame and one video frame."""
    a_end = a.start_time + a.duration
    if not (a.start_time <= lo < a_end < hi) or not ain.streams.video:
        return hi
    sv = ain.streams.video[0]
    if sv.start_time is None or sv.duration is None or not sv.frames or not sv.average_rate:
        return hi
    sv_duration = sv.frames / sv.average_rate
    if abs(sv.duration * sv.time_base - sv_duration) > Fraction(1, 1000):
        return hi
    if abs((start + duration) - (sv.start_time * sv.time_base + sv_duration)) > Fraction(1, 10**9):
        return hi
    shortfall = hi - a_end
    frame_size = a.codec_context.frame_size
    if frame_size and shortfall < frame_size and shortfall * sv.average_rate < a.rate:
        return a_end
    return hi


def _copy(video, source, output, start_s, fps, sample_rate, channels, import_grid, preroll, original_audio):
    with av.open(str(video)) as vin, av.open(str(source)) as ain:
        v, a = _track(vin, "video"), _track(ain, "audio")
        rate = a.rate
        if a.codec_context.name != "aac" or a.time_base != Fraction(1, rate):
            raise ValueError("expected AAC with a sample clock")
        if sample_rate not in (None, rate) or channels not in (None, a.channels):
            raise ValueError(f"source is {rate} Hz, {a.channels} channels")
        if not v.frames or not v.average_rate or v.start_time:
            raise ValueError("expected a zero-based job video with frame count and frame rate")
        if fps is not None and not math.isclose(float(v.average_rate), float(Fraction(str(fps))), rel_tol=1e-6):
            raise ValueError(f"job frame rate is {v.average_rate}")
        if import_grid is not None and (v.frames, v.average_rate) != import_grid:
            raise ValueError("video frame count or rate differs from the native-speed import")
        duration = v.frames / v.average_rate
        if abs(v.duration * v.time_base - duration) > Fraction(1, 1000):
            raise ValueError("video duration disagrees with the frame count")
        if not 0 <= preroll < v.frames:
            raise ValueError("preroll must leave at least one frame")
        shift = preroll / v.average_rate
        ticks = shift / v.time_base
        if ticks.denominator != 1:
            raise ValueError("cannot represent preroll on this video clock")
        duration -= shift
        start = Fraction(str(start_s)) + shift
        lo = round(start * rate)
        hi = lo + round(duration * rate)
        audio_hi = _native_audio_end(ain, a, start, duration, lo, hi)
        whole = (original_audio and import_grid is not None and not preroll and not start
                 and audio_hi <= a.duration and _original_track(source, ain, a, v))
        if whole:
            audio_hi = a.duration
        video_stamps, audio_stamps = [], []
        clock = math.lcm(rate, v.average_rate.numerator)
        options = {"movie_timescale": str(clock), "movflags": "+faststart", "use_editlist": "1"}
        with av.open(str(output), "w", format="mp4", options=options) as out:
            vo, ao = out.add_stream_from_template(v), out.add_stream_from_template(a)
            display_pts = []
            for p in _packets(vin, v):
                if preroll and (p.is_discard or p.duration * p.time_base * v.average_rate != 1):
                    raise ValueError("preroll requires one displayed frame per packet")
                if not p.is_discard:
                    display_pts.append(p.pts * p.time_base)
                p.pts -= int(ticks)
                p.dts -= int(ticks)
                video_stamps.append(_stamp(p))
                p.stream = vo
                out.mux(p)
            if import_grid is not None or preroll:
                # B frames can arrive out of order. Leave the mux and packet checks in decode order.
                frames, native_fps = import_grid or (v.frames, v.average_rate)
                if len(display_pts) != frames:
                    raise ValueError("displayed video packet count differs from the native-speed import")
                for i, pts in enumerate(sorted(display_pts)):
                    if pts * native_fps != i:
                        raise ValueError(f"unaligned video presentation time at frame {i}")
            # One full AAC frame of decoder overlap before the packet containing lo. Negative PTS
            # and the last packet's duration let the MP4 edit list present just [lo, audio_hi).
            for p in _packets(ain, a):
                if whole:
                    if p.is_corrupt or p.duration <= 0:
                        raise ValueError("invalid original AAC packet")
                else:
                    if p.pts + p.duration <= lo - a.codec_context.frame_size:
                        continue
                    if p.pts >= audio_hi:
                        break
                    p.duration = min(p.duration, audio_hi - p.pts)
                    p.pts -= lo
                    p.dts -= lo
                audio_stamps.append(_stamp(p))
                p.stream = ao
                out.mux(p)
            if not audio_stamps:
                raise ValueError("no AAC packets in the requested interval")
        return lo, audio_hi, rate, a.channels, v.average_rate, v.frames, video_stamps, audio_stamps, whole


def _verify_packets(path, kind, expected, duration):
    with av.open(str(path)) as c:
        s = _track(c, kind)
        actual = [_stamp(p) for p in _packets(c, s)]
        if actual != expected:
            raise ValueError(f"{kind} packet payload, PTS, DTS or duration changed")
        if s.start_time or s.duration * s.time_base != duration:
            raise ValueError(f"unexpected {kind} presentation interval")
        digest = hashlib.sha256(b"".join(bytes.fromhex(row[-1]) for row in actual)).hexdigest()
        return dict(packets=len(actual), packet_hashes_sha256=digest, duration_s=float(duration))


def _visible(video, output, speed, frames, preroll):
    """Prove the edit list presents the complete suffix of the job at native speed."""
    from itertools import islice
    from freedirector.film import _decoded

    with av.open(str(output)) as c:
        stream = _track(c, "video")
        width, height = stream.width, stream.height
        if stream.average_rate != speed or any(p.is_discard != (p.pts < 0) for p in _packets(c, stream)):
            raise ValueError("unexpected preroll or frame rate")
    before = islice(_decoded(str(video), (width, height, frames), speed), preroll, None)
    after = _decoded(str(output), (width, height, frames - preroll), speed)
    digest = hashlib.sha256()
    for i, (x, y) in enumerate(zip(before, after, strict=True)):
        values = y.to_ndarray()
        if x.format.name != y.format.name or not np.array_equal(x.to_ndarray(), values):
            raise ValueError(f"visible frame {i} differs from job frame {i + preroll}")
        digest.update(values.tobytes())
    return dict(exact_visible_frames=frames - preroll, native_sha256=digest.hexdigest())


def _samples(path, start, length, rate, channels, *, first_packet=None):
    """Samples at their presentation positions. A missing sample is distinct from a silent one."""
    values = np.zeros((channels, length), np.float32)
    present = np.zeros(length, bool)
    with av.open(str(path)) as c:
        packets = c.demux(audio=0)
        frames = (f for p in packets if first_packet is None or p.pts is None
                  or p.pts * p.time_base >= first_packet for f in p.decode())
        for frame in frames:
            if frame.sample_rate != rate or len(frame.layout.channels) != channels or frame.pts is None:
                raise ValueError("audio format changed or sample timestamp missing")
            pos = frame.pts * frame.time_base * rate
            if pos.denominator != 1:
                raise ValueError("audio PTS is off the sample grid")
            offset = int(pos) - start
            if offset >= length:
                break
            if offset + frame.samples <= 0:
                continue
            left, right = max(offset, 0), min(offset + frame.samples, length)
            if present[left:right].any():
                raise ValueError("overlapping audio timestamps")
            values[:, left:right] = frame.to_ndarray()[:, left - offset:right - offset]
            present[left:right] = True
    return values, present


def export(video, source, start_s, output, *, fps=None, sample_rate=None, channels=None, gaps="error",
           import_grid=None, preroll=0, original_audio=True):
    """Copy the job video and source AAC into a new MP4. Rates are assertions, never conversions.
    import_grid checks the frame count, rate and every display PTS against the native-speed import.
    On a complete bound source grid keep the original AAC end, even beyond the last picture.
    Caller-selected and generated audio use the requested interval.
    preroll leaves the first N frames in the file and advances the audio equally.
    When source is a video+AAC file and the export ends at its native video end, a source-native AAC tail
    ending within one AAC frame and one video frame before that video end keeps its original packets and
    playable duration without padding; cuts, truncations, offsets, audio-only sources and gaps stay strict.
    With gaps='preserve', allow identical internal PTS gaps on both sides. Publish only on success."""
    output = Path(output)
    if output.resolve() in (Path(video).resolve(), Path(source).resolve()):
        raise ValueError("choose a separate output")
    if gaps not in ("error", "preserve") or start_s < 0:
        raise ValueError("expected gaps error or preserve and a non-negative start")
    output.parent.mkdir(parents=True, exist_ok=True)
    inputs = _identity(video), _identity(source)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "mux.mp4"
        lo, hi, rate, count, speed, frames, v, a, whole = _copy(
            video, source, path, start_s, fps, sample_rate, channels, import_grid, preroll, original_audio)
        length = hi - lo
        video_end = (frames - preroll) / speed
        if whole and a[-1][0] + a[-1][2] != Fraction(length, rate):
            _restore_audio_end(path, Fraction(length, rate), video_end)
        video_report = _verify_packets(path, "video", v, video_end)
        if preroll:
            video_report.update(_visible(video, path, speed, frames, preroll))
        audio_report = _verify_packets(path, "audio", a, Fraction(length, rate))
        if whole:
            source_audio = _decoded_audio(source, rate, count, length)
            decoded, missing, _ = source_audio
            if not decoded or missing >= length or (missing and gaps == "error"):
                raise ValueError("audio gaps differ or are not allowed")
            if source_audio != _decoded_audio(path, rate, count, length):
                raise ValueError("decoded original AAC samples or timestamps changed")
            audio_report.update(decoded_samples=decoded)
            error = 0.0
        else:
            # AAC perceptual noise substitution depends on decoder history. Start both decoders on
            # the same packet, including the saved overlap, so equal packets have the same history.
            first_packet = Fraction(lo, rate) + a[0][0]
            x, before = _samples(source, lo, length, rate, count, first_packet=first_packet)
            y, after = _samples(path, 0, length, rate, count)
            if not np.array_equal(before, after) or not before.any() or (gaps == "error" and not before.all()):
                raise ValueError("audio gaps differ or are not allowed")
            error = float(np.abs(x - y).max())
            if not error <= 1e-5:
                raise ValueError(f"decoded AAC samples differ by {error:g}")
            missing = int((~before).sum())
        if inputs != (_identity(video), _identity(source)):
            raise ValueError("media changed during export")
        os.replace(path, output)
    return dict(path=str(output), video=dict(video_report, fps=str(speed), frames=frames - preroll,
                                       job_frames=frames, first_job_frame=preroll),
                audio=dict(audio_report, sample_rate=rate, channels=count, start_sample=lo, samples=length,
                           missing=missing, max_abs_error=error), packets_verified=True)


def has_soundtrack(source):
    """Only a source with no audio stream qualifies for silent delivery."""
    with av.open(str(source)) as movie:
        return bool(movie.streams.audio)


def _crop420(yuv, box):
    """Remove only the recorded canvas border, without an RGB round trip or a resample."""
    x, y, right, bottom = box
    h, w = len(yuv)*2//3, yuv.shape[1]
    if (not 0 <= x < right <= w or not 0 <= y < bottom <= h
            or any(type(v) is not int or v % 2 for v in box)):
        raise ValueError("Use an even source box inside the YUV canvas")
    planes = yuv[h:].reshape(2, h//2, w//2)
    chroma = planes[:, y//2:bottom//2, x//2:right//2]
    return np.concatenate((yuv[y:bottom, x:right], chroma.reshape(-1, right-x)))


def _physical_frames(path, rate, count, expected=None):
    """Decode without the presentation edit list. Allow an initial DTS offset for reordered pictures."""
    actual = hashlib.sha256() if expected is not None else None
    frames = 0
    with av.open(str(path), options={"ignore_editlist": "1"}) as movie:
        for frame in movie.decode(video=0):
            if frame.pts is None:
                raise ValueError("missing delivery video timestamp")
            stamp = frame.pts * frame.time_base
            if not frames:
                first = stamp if expected is None else 0
            if (stamp - first) * rate != frames:
                raise ValueError("unexpected delivery video timestamp")
            if actual is not None:
                actual.update(frame.to_ndarray(format="yuv420p").tobytes())
            frames += 1
    if frames != count or (actual is not None and actual.digest() != expected.digest()):
        raise ValueError("physical delivery differs from the requested frames")
    return frames


def interval(video, source, start_s, output, total, first, count, *, source_box=None, original_audio=True):
    """Deliver only these 24 Hz job frames. Preserve silence or the original AAC at the same offset."""
    rate = 24
    if not 0 <= first < first + count <= total:
        raise ValueError("empty or out-of-range delivery")
    audio = has_soundtrack(source)
    output = Path(output)
    if output.resolve() in {Path(video).resolve(), Path(source).resolve()}:
        raise ValueError("choose a separate output")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        rendered = Path(tmp) / "verified.mp4"
        if count == total and audio and source_box is None:
            result = export(video, source, start_s, rendered, import_grid=(total, rate), gaps="preserve",
                            original_audio=original_audio)
            result["video"]["physical_frames"] = _physical_frames(rendered, rate, count)
            os.replace(rendered, output)
            return dict(result, path=str(output))
        cut = Path(tmp) / "interval.mp4"
        expected = hashlib.sha256()
        with av.open(str(video)) as src, av.open(str(cut), "w") as dst:
            v = _track(src, "video")
            if v.frames != total or v.average_rate != rate or v.start_time:
                raise ValueError("unexpected job video grid")
            stream = dst.add_stream("libx264", rate=rate)
            if source_box is None:
                stream.width, stream.height = v.width, v.height
            else:
                x, y, right, bottom = source_box
                stream.width, stream.height = right-x, bottom-y
            stream.pix_fmt = "yuv420p"
            stream.options = {"crf": "0", "preset": "veryfast"}
            for i, frame in enumerate(src.decode(v)):
                if i >= first + count:
                    break
                if frame.pts * frame.time_base * rate != i:
                    raise ValueError("unexpected job video timestamp")
                if i < first:
                    continue
                yuv = frame.to_ndarray(format="yuv420p")
                if source_box is not None:
                    yuv = _crop420(yuv, source_box)
                expected.update(yuv.tobytes())
                picture = av.VideoFrame.from_ndarray(yuv, format="yuv420p")
                picture.pts = i - first
                dst.mux(stream.encode(picture))
            dst.mux(stream.encode())
        if audio:
            result = export(cut, source, Fraction(str(start_s)) + Fraction(first, rate),
                            rendered, import_grid=(count, rate), gaps="preserve", original_audio=False)
        else:
            packets = []
            with av.open(str(cut)) as movie, av.open(str(rendered), "w") as dest:
                video_in = _track(movie, "video")
                out = dest.add_stream_from_template(video_in)
                for packet in _packets(movie, video_in):
                    packets.append(_stamp(packet))
                    packet.stream = out
                    dest.mux(packet)
            report = _verify_packets(rendered, "video", packets, Fraction(count, rate))
            result = dict(video=dict(report, fps=str(rate), frames=count), audio=None, packets_verified=True)
        frames = _physical_frames(rendered, rate, count, expected)
        os.replace(rendered, output)
        result["video"].update(first_job_frame=first, job_frames=total, physical_frames=frames)
        if source_box is not None:
            result["video"].update(source_box=source_box, width=right-x, height=bottom-y)
        return dict(result, path=str(output))
