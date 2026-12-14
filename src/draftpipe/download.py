"""Этап загрузки: субтитры, очистка, нарезка. Видеокарта не нужна, можно запускать во время игры."""
import time

from . import ytdlp
from .errors import OK
from .laptop import keep_awake
from .runner import run_video
from .stages import STAGES, read_videos

STOPPED = 130


def run_download(cfg, ids=None, selection=None, links=None) -> int:
    videos = read_videos(cfg, ids, selection, links)
    d, total = cfg["download"], sum(s for _, s in videos)
    done_s, ready, failed, refusals, since_rest = 0, 0, [], 0, 0
    print(f"Роликов: {len(videos)}. Можно играть и закрывать окна программ, видеокарта не нужна. "
          "Остановить: Ctrl+C", flush=True)
    try:
        with keep_awake(cfg["work"]):
            for n, (video, seconds) in enumerate(videos, 1):
                if since_rest >= d["rest_every"]:
                    print(f"Отдых {d['rest_minutes']} мин, чтобы не нагружать YouTube", flush=True)
                    time.sleep(d["rest_minutes"] * 60)
                    since_rest = 0
                before = ytdlp.requests
                r = run_video(cfg, video, STAGES)
                since_rest += ytdlp.requests > before
                done_s += seconds
                share = done_s / total if total else n / len(videos)
                print(f"[{n}/{len(videos)}] {share:.0%} {video}: {'готово' if r.code == OK else r.reason}",
                      flush=True)
                if r.code == OK:
                    ready += 1
                    refusals = 0
                    continue
                failed.append(r)
                refusals = refusals + 1 if ytdlp.REFUSED in r.reason else 0
                if refusals >= d["stop_after_refusals"]:
                    print(f"\nЗагрузка остановлена: YouTube отказал {refusals} раза подряд. "
                          "Подождите несколько часов и запустите снова")
                    break
    except KeyboardInterrupt:
        print("\nОстановлено. Следующий запуск продолжит с этого места")
        return STOPPED
    print(f"\nготово: {ready}, не получено: {len(failed)}, осталось: {len(videos) - ready - len(failed)}")
    for r in failed:
        print(f"  {r.video_id}: код {r.code}, {r.reason}")
    return failed[0].code if failed else OK
