"""Расшифровка звука для роликов без годных субтитров (ТЗ §3.1 п. 6, §8.3).

Звук скачивается только с разрешения владельца, после расшифровки удаляется. Видеокарта — по правилам сторожа:
запустили игру — расшифровка обрывается и начнётся заново после игры.
"""
import gc
import glob
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from . import chunker, fsio, llm, ytdlp
from .errors import ASR, CONFIG, NO_DATA, OK, PipelineError
from .gpu_programs import Watch
from .laptop import gpu, keep_awake
from .runner import Context, load_state
from .log import RunLog
from .stages import read_videos
from .subs_clean import stamp
from .transcript import normalize, problems, quality
from .turn import wait_turn

CHECK_EVERY_S = 2  # как часто спрашивать сторожа во время расшифровки
# Признаки неуверенного куска, как в самом Whisper: такие куски он сам пересчитывает.
LOW_LOGPROB, HIGH_COMPRESSION, NO_SPEECH = -1.0, 2.4, 0.6
_model = None


def cuda_libraries() -> None:
    """Библиотеки CUDA из пакетов nvidia-* лежат в site-packages; Windows ищет их по PATH."""
    found = glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin"))
    os.environ["PATH"] = os.pathsep.join([*found, os.environ.get("PATH", "")])


def model(cfg):
    global _model
    if _model is None:
        cuda_libraries()
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise PipelineError(CONFIG, "не установлен faster-whisper: python -m pip install faster-whisper") from e
        a = cfg["asr"]
        _model = WhisperModel(a["model"], device=a["device"], compute_type=a["compute_type"],
                              download_root=str(cfg.root / "models"))
    return _model


def release() -> None:
    """Отдать видеопамять: модель удаляется целиком."""
    global _model
    _model = None
    gc.collect()


def free_vram_mb() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return int(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def allowed(cfg, video, allow) -> bool:
    f = cfg["fetch"]
    return f["audio_download"] and (allow or video in f["audio_ids"])


def fetch_audio(cfg, folder, video) -> Path:
    """Только звук, без перекодирования: ffmpeg не нужен. Видеокарта не нужна."""
    have = sorted(p for p in (folder / "audio").glob(f"{video}.*") if p.suffix in (".m4a", ".webm", ".opus", ".mp4"))
    if have:
        return have[0]
    target = fsio.make_dir(cfg.root, folder / "audio")
    r = ytdlp.call(cfg, ["-f", "bestaudio[ext=m4a]/bestaudio", "--no-playlist", "--force-overwrites",
                         "--paths", str(target), "--output", "%(id)s.%(ext)s"], f"https://www.youtube.com/watch?v={video}")
    ytdlp.clients(r)
    have = sorted(p for p in target.glob(f"{video}.*") if not p.name.endswith((".part", ".ytdl")))
    if not have:
        raise PipelineError(NO_DATA, "YouTube не отдал звук")
    return have[0]


def uncertain(s) -> bool:
    return s.avg_logprob < LOW_LOGPROB or s.compression_ratio > HIGH_COMPRESSION or s.no_speech_prob > NO_SPEECH


def transcribe(cfg, audio, language, busy) -> tuple[list, str]:
    """Сегменты и язык. busy() отвечает, кому нужна видеокарта; ответил — расшифровка обрывается."""
    a = cfg["asr"]
    extra = {}
    if a["use_glossary_prompt"]:  # термины словаря подсказываются модели: «мегаморфный», а не «монолитный»
        words = [w.strip() for w in cfg.path("glossary").read_text(encoding="utf-8").splitlines() if w.strip()]
        extra["hotwords"] = ", ".join(words)
    if a["batch_size"] > 1:
        # Пакетный режим: несколько кусков звука сразу, в 2–4 раза быстрее. Он сам режет звук по паузам.
        from faster_whisper import BatchedInferencePipeline
        segments, info = BatchedInferencePipeline(model(cfg)).transcribe(
            str(audio), language=language, beam_size=a["beam_size"], batch_size=a["batch_size"],
            condition_on_previous_text=False, temperature=0, **extra)
    else:
        segments, info = model(cfg).transcribe(
            str(audio), language=language, beam_size=a["beam_size"], vad_filter=a["vad_filter"],
            condition_on_previous_text=a["condition_on_previous_text"], temperature=0, **extra)
    out, checked = [], time.monotonic()
    for s in segments:  # расшифровка идёт по мере чтения: между кусками можно остановиться
        text = " ".join(s.text.split())
        if text:
            out.append({"i": len(out), "start": round(s.start, 3), "end": round(s.end, 3), "text": text,
                        "avg_logprob": round(s.avg_logprob, 3), "no_speech_prob": round(s.no_speech_prob, 3),
                        "compression_ratio": round(s.compression_ratio, 3), "uncertain": uncertain(s)})
        if time.monotonic() - checked >= CHECK_EVERY_S:
            checked = time.monotonic()
            temp, _ = gpu(samples=1)
            if temp is not None and temp >= cfg["work"]["pause_temp_c"]:
                raise llm.Interrupted(f"видеокарта горячая: {temp} °C")
            if name := busy():
                raise llm.Interrupted(f"запущена игра: {name}")
    return out, info.language


def cut_loops(segments) -> tuple[list, list]:
    """Whisper иногда повторяет одну фразу много раз подряд. Повторы с третьего подряд вырезаются и запоминаются."""
    kept, cut = [], []
    for s in segments:
        if len(kept) >= 2 and normalize(s["text"]) == normalize(kept[-1]["text"]) == normalize(kept[-2]["text"]):
            cut.append({"start": s["start"], "end": s["end"], "text": s["text"]})
        else:
            kept.append(s)
    return [s | {"i": n} for n, s in enumerate(kept)], cut


def checks_for_asr(checks) -> dict:
    return checks | {"max_gap_s": checks["asr_max_gap_s"],
                     **{f"min_cyr_ratio_{lang}": checks["asr_min_cyr_ratio"] for lang in ("ru", "uk")}}


def save(cfg, ctx, segments, language, duration) -> dict:
    total = len(segments)
    segments, cut = cut_loops(segments)
    q = quality(segments, duration)
    q["loops_cut"] = cut
    q["uncertain_share"] = round(sum(s["uncertain"] for s in segments) / max(len(segments), 1), 3)
    if segments:  # у расшифровки конец фразы точный, в отличие от субтитров: покрытие до конца последней фразы
        q["coverage"] = round(min(segments[-1]["end"], duration) / duration, 3)
    bad = problems(segments, q, language, checks_for_asr(cfg["checks"]))
    if total and len(cut) / total > cfg["checks"]["asr_max_loop_share"]:
        bad.append(f"зацикленных повторов {len(cut)} из {total}, допустимо {cfg['checks']['asr_max_loop_share']:.0%}")
    if q["uncertain_share"] > cfg["checks"]["max_uncertain_share"]:
        bad.append(f"неуверенных кусков {q['uncertain_share']}, допустимо {cfg['checks']['max_uncertain_share']}")
    if bad:  # отвергнутое сохраняем, чтобы человек мог посмотреть, а не гадать
        fsio.write_json(cfg.root, ctx.dir / "subs" / "asr-rejected.json", {"quality": q, "problems": bad, "segments": segments})
        raise PipelineError(ASR, f"расшифровка не прошла проверку: {'; '.join(bad)}")
    model_name = cfg["asr"]["model"]
    fsio.write_json(cfg.root, ctx.dir / "transcript.json", {
        "schema_version": 1, "video_id": ctx.video_id, "source": f"asr:{model_name}", "language": language,
        "duration_s": duration, "segments": segments, "quality": q,
        "sha256_text": fsio.sha256_json([s["text"] for s in segments])})
    fsio.write_text(cfg.root, ctx.dir / "transcript.txt",
                    "\n".join(f"[{stamp(s['start'])}] {s['text']}" for s in segments) + "\n")
    fsio.write_text(cfg.root, ctx.dir / "subs" / f"{ctx.video_id}.asr-{model_name}.clean.txt",
                    "\n".join(s["text"] for s in segments) + "\n")
    chunker.run(ctx)
    return q


def _note(cfg, ctx, **fields) -> None:
    state = load_state(ctx.dir / "state.json", ctx.video_id)
    state["stages"]["asr"] = fields | {"at": datetime.now().astimezone().isoformat(timespec="seconds")}
    fsio.write_json(cfg.root, ctx.dir / "state.json", state)


def one(cfg, video, allow) -> str:
    """Расшифровывает ролик. Возвращает строку для отчёта; ошибка — PipelineError."""
    folder = cfg.root / "data" / video
    ctx = Context(cfg, video, folder, RunLog(cfg.root))
    if (folder / "transcript.json").is_file():
        return "уже есть текст, пропущен"
    if not (folder / "meta.json").is_file():
        raise PipelineError(NO_DATA, f"сначала: draftpipe download --ids {video}")
    if not allowed(cfg, video, allow):
        raise PipelineError(NO_DATA, "скачивание звука не разрешено: fetch.audio_download и fetch.audio_ids "
                                     "(needs_owner_decision: audio)")
    meta = fsio.read_json(folder / "meta.json")
    audio = fetch_audio(cfg, folder, video)
    language = cfg["asr"]["language"]
    language = (meta.get("language") or None) if language == "registry" else None if language == "auto" else language
    while True:
        wait_turn(cfg)
        try:
            llm.unload(cfg)
        except PipelineError:
            pass  # Ollama не запущена: видеопамять и так свободна
        free = free_vram_mb()
        if free is not None and free < cfg["asr"]["min_free_vram_mb"]:
            release()
            print(f"Мало свободной видеопамяти: {free} МБ, жду", flush=True)
            time.sleep(60)
            continue
        busy, began = Watch(cfg["work"]), time.monotonic()
        try:
            segments, heard = transcribe(cfg, audio, language, busy)
            break
        except llm.Interrupted as e:
            release()
            print(f"Уступаю видеокарту: {e}. Ролик {video} расшифрую заново", flush=True)
        finally:
            busy.close()
    spent = time.monotonic() - began
    try:
        q = save(cfg, ctx, segments, heard, meta["duration_s"])
    except PipelineError as e:
        _note(cfg, ctx, status="failed", exit_code=e.code, reason=e.reason, seconds=round(spent))
        raise
    _note(cfg, ctx, status="ok", exit_code=OK, seconds=round(spent), language=heard, model=cfg["asr"]["model"])
    if cfg["fetch"]["delete_audio_after_asr"]:
        fsio.remove_file(cfg.root, audio)
    loops = f", вырезано повторов {len(q['loops_cut'])}" if q["loops_cut"] else ""
    return (f"готово за {spent / 60:.1f} мин, язык {heard}, неуверенных кусков {q['uncertain_share']:.0%}, "
            f"кириллица {q['cyr_ratio']:.0%}{loops}")


def pending(cfg) -> list:
    """Ролики очереди, у которых не получилось текста по субтитрам."""
    return [v for v, _ in read_videos(cfg) if not (cfg.root / "data" / v / "transcript.json").is_file()
            and (cfg.root / "data" / v / "meta.json").is_file()]


def run_asr(cfg, ids=None, selection=None, links=None, allow=False) -> int:
    asked = ids is not None or links is not None or selection is not None
    videos = [v for v, _ in read_videos(cfg, ids, selection, links)] if asked else pending(cfg)
    if not cfg["fetch"]["audio_download"]:
        raise PipelineError(NO_DATA, "скачивание звука выключено: fetch.audio_download: false")
    print(f"Роликов: {len(videos)}. Звук скачивается без видеокарты, расшифровка ждёт, пока она свободна", flush=True)
    failed = []
    try:
        with keep_awake(cfg["work"]):
            for n, video in enumerate(videos, 1):
                try:
                    print(f"[{n}/{len(videos)}] {video}: {one(cfg, video, allow)}", flush=True)
                except PipelineError as e:
                    print(f"[{n}/{len(videos)}] {video}: код {e.code}, {e.reason}", flush=True)
                    failed.append(e)
    finally:
        release()
    print(f"\nготово: {len(videos) - len(failed)}, не получилось: {len(failed)}")
    return failed[0].code if failed else OK
