"""Стадии meta и subs: сведения о ролике и автосубтитры. Видео и звук не скачиваются."""
import json
from datetime import datetime

from . import fsio, ytdlp
from .errors import NO_DATA, PipelineError


def meta(ctx) -> None:
    r = ytdlp.call(ctx.cfg, ["--skip-download", "--dump-single-json"],
                   f"https://www.youtube.com/watch?v={ctx.video_id}")
    used = ytdlp.clients(r)
    try:
        d = json.loads(r.stdout)
        if d["id"] != ctx.video_id or not isinstance(d["title"], str):
            raise ValueError("другой ролик или нет названия")
        date = datetime.strptime(d["upload_date"], "%Y%m%d").date().isoformat()
        duration, live = d.get("duration"), d.get("live_status")
        # Берём только нужное: в полном ответе есть ссылки с IP-адресом.
        result = {"schema_version": 1, "id": d["id"], "title": d["title"], "channel": d.get("channel"),
                  "channel_id": d.get("channel_id"), "upload_date": date, "duration_s": duration,
                  "language": d.get("language"), "auto_tracks": sorted(_originals(d)),
                  "manual_tracks": sorted(d.get("subtitles") or {}), "client": used}
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise PipelineError(NO_DATA, f"YouTube ответил непонятно: {type(e).__name__}") from e
    if live in ("is_live", "is_upcoming", "post_live"):
        raise PipelineError(NO_DATA, "ролик ещё не вышел или идёт эфир")
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration <= 0:
        raise PipelineError(NO_DATA, "YouTube не сообщил длительность ролика")
    fsio.write_json(ctx.cfg.root, ctx.dir / "meta.json", result)


def _originals(d) -> list:
    return list(d.get("automatic_captions") or {})


def choose_track(meta, wanted) -> str:
    """Первая подходящая дорожка. Машинный перевод не берём: цитаты из него не слова автора."""
    tracks, language = meta["auto_tracks"], meta["language"]
    original_known = any(t.endswith("-orig") for t in tracks)
    for lang in wanted:
        if lang not in tracks:
            continue
        if lang.endswith("-orig") or (not original_known and language in (lang, None)):
            return lang
    spoken = [t for t in tracks if t.endswith("-orig")] or language or "неизвестен"
    raise PipelineError(NO_DATA, f"нет подходящих автосубтитров, язык ролика: {spoken} "
                                 "(needs_owner_decision: audio)")


def track(ctx) -> str:
    return choose_track(fsio.read_json(ctx.dir / "meta.json"), ctx.cfg["fetch"]["subtitle_langs"])


def sub_name(ctx, ending) -> str:
    return f"subs/{ctx.video_id}.{track(ctx)}.{ending}"


def subs(ctx) -> None:
    target = ctx.dir / sub_name(ctx, "vtt")
    # Сюда пишет сам yt-dlp, поэтому папку проверяем до запуска.
    folder = fsio.make_dir(ctx.cfg.root, target.parent)
    r = ytdlp.call(ctx.cfg, ["--skip-download", "--write-auto-subs", "--sub-format", "vtt",
                             "--sub-langs", track(ctx), "--force-overwrites",
                             "--sleep-subtitles", str(ctx.cfg["fetch"]["sleep_subtitles_s"]),
                             "--paths", str(folder), "--output", "%(id)s.%(ext)s"],
                   f"https://www.youtube.com/watch?v={ctx.video_id}")
    ytdlp.clients(r)
    if not target.is_file() or not target.read_bytes().startswith(b"WEBVTT"):
        raise PipelineError(NO_DATA, "YouTube не отдал файл субтитров (needs_owner_decision: audio)")
