import os
import time
import json
import uuid
import random
import asyncio
from typing import TYPE_CHECKING
from config.logger import setup_logging
from core.utils.health import get_status

if TYPE_CHECKING:
    from core.connection import ConnectionHandler
from core.utils.dialogue import Message
from core.providers.tts.dto.dto import SentenceType
from core.utils.wakeup_word import WakeupWordsConfig
from core.handle.sendAudioHandle import sendAudioMessage, send_tts_message
from core.handle.reportHandle import pcm_to_wav
from core.providers.tools.device_mcp import (
    MCPClient,
    send_mcp_initialize_message,
    send_mcp_tools_list_request,
)
from core.utils.util import (
    audio_file_to_wav_bytes,
    audio_to_conn_data,
    audio_to_data,
    opus_datas_to_wav_bytes,
    remove_punctuation_and_length,
)

TAG = __name__
_wakeup_logger = setup_logging()

WAKEUP_CONFIG = {
    "refresh_time": 10,
    "responses": [
        "我一直都在呢，您请说。",
        "在的呢，请随时吩咐我。",
        "来啦来啦，请告诉我吧。",
        "您请说，我正听着。",
        "请您讲话，我准备好了。",
        "请您说出指令吧。",
        "我认真听着呢，请讲。",
        "请问您需要什么帮助？",
        "我在这里，等候您的指令。",
    ],
}

# 唤醒回复预设（面板 wakeup_replies，四句健康感知文案）。
# 语义（任务原文为准）：
#   整个 wakeup_replies 键缺失 -> 走老行为（随机 9 句）；
#   键存在但个别句缺失 -> 用下面 4 句默认补；
#   enable=false -> 直接返回 False（唤醒词当作普通话语交给 LLM，不播回复）。
WAKEUP_REPLY_DEFAULTS = {
    "healthy": "我在",
    "network_down": "网络已断开",
    "llm_down": "LLM不可用",
    "tts_down": "TTS不可用",
}
WAKEUP_REPLY_KEYS = ("healthy", "network_down", "llm_down", "tts_down")
# 预设缓存音频：config/assets/wakeup_reply_<key>.wav（固定名）。
# 元数据（文案、音色、生成时间）存在 data/.wakeup_replies.json，不复用
# WakeupWordsConfig 的 data/.wakeup_words.yaml——那边的 get_wakeup_response
# 要求文件 >=15KB，预设短句（“我在”约 0.3~0.7 秒）可能不到 15KB 会被误判失效。
WAKEUP_REPLY_META_FILE = "data/.wakeup_replies.json"
# 预设音频只要是个非空 wav 就算有效（短句也可能只有十几 KB），1KB 是底线。
WAKEUP_REPLY_MIN_BYTES = 1024

# 创建全局的唤醒词配置管理器
wakeup_words_config = WakeupWordsConfig()

# 用于防止并发调用wakeupWordsResponse的锁
_wakeup_response_lock = asyncio.Lock()

# 用于防止并发刷新预设缓存的锁（与随机回复的锁分开，互不阻塞）
_wakeup_reply_lock = asyncio.Lock()


def _wakeup_reply_file(key):
    return os.path.join("config", "assets", f"wakeup_reply_{key}.wav")


def _wakeup_replies_config(conn):
    """读面板的 wakeup_replies 配置，返回 (replies_dict, enabled)。

    replies_dict 为 None 表示配置里根本没有 wakeup_replies 键 -> 走老行为。
    键存在时缺失的单句用默认补；enable 缺失默认 True。
    """
    replies = conn.config.get("wakeup_replies")
    if replies is None:
        return None, True
    if not isinstance(replies, dict):
        return None, True
    merged = dict(WAKEUP_REPLY_DEFAULTS)
    for key in WAKEUP_REPLY_KEYS:
        value = replies.get(key)
        if isinstance(value, str) and value.strip():
            merged[key] = value
    return merged, bool(replies.get("enable", True))


def _load_reply_meta():
    try:
        with open(WAKEUP_REPLY_META_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_reply_meta(meta):
    try:
        os.makedirs(os.path.dirname(WAKEUP_REPLY_META_FILE), exist_ok=True)
        with open(WAKEUP_REPLY_META_FILE, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
    except OSError as e:
        _wakeup_logger.bind(tag=TAG).warning(f"保存唤醒回复预设元数据失败: {e}")


def _get_preset_reply(key, text, voice):
    """取预设 key 的缓存音频。命中返回文件路径，否则返回 None。

    命中条件：元数据里有登记、文件存在且 >1KB、登记的文案与当前配置一致、
    登记的音色与当前一致。任一条件不满足都算过期（后台刷新，下次唤醒可用）。
    """
    meta = _load_reply_meta()
    entry = meta.get(key)
    if not isinstance(entry, dict):
        return None
    if entry.get("text") != text or entry.get("voice") != voice:
        return None
    file_path = entry.get("file_path") or _wakeup_reply_file(key)
    if not os.path.isfile(file_path):
        return None
    try:
        if os.path.getsize(file_path) < WAKEUP_REPLY_MIN_BYTES:
            return None
    except OSError:
        return None
    return file_path


async def refresh_wakeup_reply_cache(conn):
    """后台生成/刷新 4 句预设的缓存音频（联网时）。

    只生成缺失或过期的那几句（文案或音色变了算过期）；唤醒时只读缓存、不现调 TTS。
    生成失败不抛异常（下次唤醒再试，本次走老随机回复）。
    """
    if not conn.tts:
        return
    replies, enabled = _wakeup_replies_config(conn)
    if replies is None or not enabled:
        return
    if _wakeup_reply_lock.locked():
        return
    voice = getattr(conn.tts, "voice", "default") or "default"
    await _wakeup_reply_lock.acquire()
    try:
        for key in WAKEUP_REPLY_KEYS:
            text = replies[key]
            if _get_preset_reply(key, text, voice):
                continue
            try:
                tts_result = await asyncio.to_thread(conn.tts.to_tts, text)
                if not tts_result:
                    continue
                if isinstance(tts_result, str):
                    wav_bytes = await asyncio.to_thread(
                        audio_file_to_wav_bytes, tts_result, conn.sample_rate
                    )
                else:
                    wav_bytes = opus_datas_to_wav_bytes(
                        tts_result, sample_rate=conn.sample_rate
                    )
                file_path = _wakeup_reply_file(key)
                with open(file_path, "wb") as f:
                    f.write(wav_bytes)
                meta = _load_reply_meta()
                meta[key] = {
                    "text": text,
                    "voice": voice,
                    "file_path": file_path,
                    "time": time.time(),
                }
                _save_reply_meta(meta)
                # 覆写后立刻预编码，下次唤醒直接命中缓存，编码成本不占用唤醒响应路径
                await audio_to_data(file_path, use_cache=True)
                conn.logger.bind(tag=TAG).info(
                    f"唤醒回复预设缓存已生成: {key}={text}"
                )
            except Exception as e:
                conn.logger.bind(tag=TAG).warning(
                    f"唤醒回复预设缓存生成失败 ({key}={text}): {e}"
                )
    finally:
        if _wakeup_reply_lock.locked():
            _wakeup_reply_lock.release()


# create_task 的强引用池：事件循环对任务只持弱引用，不留引用的话任务可能在完成前
# 被 GC（唤醒回复收尾、MCP 预发、缓存刷新都会静默中断，症状是提醒/回复莫名丢失）。
_BACKGROUND_TASKS: set = set()


def _spawn(coro, name=None) -> asyncio.Task:
    """create_task + 强引用 + 异常落日志。"""
    task = asyncio.create_task(coro, name=name)
    _BACKGROUND_TASKS.add(task)

    def _reap(t: asyncio.Task) -> None:
        _BACKGROUND_TASKS.discard(t)
        if not t.cancelled() and t.exception() is not None:
            _wakeup_logger.bind(tag=TAG).error(f"{t.get_name()} 异常: {t.exception()}")

    task.add_done_callback(_reap)
    return task


async def _play_wakeup_reply(conn, file_path, text):
    """播一段唤醒回复音频（预设与随机共用）：置 just_woken_up、发 tts start、发音频帧。"""
    conn.just_woken_up = True
    await send_tts_message(conn, "start")
    # 按连接格式取帧：pcm 出 conn.sample_rate 裸流，opus 出 opus 帧
    audio_packets = await audio_to_conn_data(conn, file_path)
    conn.client_abort = False
    # 将唤醒词回复视为新会话，生成新的 sentence_id，确保流控器重置
    conn.sentence_id = str(uuid.uuid4().hex)
    # 补充对话
    conn.dialogue.put(Message(role="assistant", content=text))
    conn.logger.bind(tag=TAG).info(f"播放唤醒词回复: {text}")
    await sendAudioMessage(conn, SentenceType.FIRST, audio_packets, text)
    _spawn(_finish_wakeup_reply(conn), "wakeup-reply-finish")


async def handleHelloMessage(conn: "ConnectionHandler", msg_json):
    """处理hello消息"""
    audio_params = msg_json.get("audio_params")
    if audio_params:
        # 仅 pcm（web 裸流）切换出帧方式；采样率恒用配置值
        if str(audio_params.get("format") or "").strip().lower() == "pcm":
            conn.audio_format = "pcm"
            # 回显协商结果
            conn.welcome_msg = {
                **conn.welcome_msg,
                "audio_params": {
                    **conn.welcome_msg.get("audio_params", {}),
                    "format": "pcm",
                },
            }
            # conn 未绑定时跳过，open 会按协商格式建
            if conn.tts is not None and conn.tts.conn is not None:
                conn.tts.ensure_encoder()
    features = msg_json.get("features")
    if features:
        conn.logger.bind(tag=TAG).debug(f"客户端特性: {features}")
        conn.features = features
        if features.get("mcp"):
            conn.logger.bind(tag=TAG).debug("客户端支持MCP")
            conn.mcp_client = MCPClient()
        if features.get("aec"):
            conn.logger.bind(tag=TAG).debug("客户端启用了服务端AEC")
            conn.client_aec = True

    await conn.websocket.send(json.dumps(conn.welcome_msg))
    # 握手/唤醒也算一次活动：避免 WS 建连静默 >120 秒后首次唤醒，第一帧静音就被
    # no_voice_close_connect 按建连时间算出的沉默时长立刻断链
    conn.last_activity_time = time.time() * 1000

    # The device waits for the server hello before processing MCP messages.
    if features and features.get("mcp"):
        _spawn(send_mcp_initialize_message(conn), "mcp-initialize")
        # 并发预发 tools/list，让帧排在 audio 流之前到达 client
        _spawn(send_mcp_tools_list_request(conn), "mcp-tools-list")


async def checkWakeupWords(conn: "ConnectionHandler", text):
    enable_wakeup_words_response_cache = conn.config[
        "enable_wakeup_words_response_cache"
    ]

    # 等待tts初始化，最多等待3秒
    start_time = time.time()
    while time.time() - start_time < 3:
        if conn.tts:
            break
        await asyncio.sleep(0.1)
    else:
        return False

    if not enable_wakeup_words_response_cache:
        return False

    _, filtered_text = remove_punctuation_and_length(text)
    if filtered_text not in conn.config.get("wakeup_words"):
        return False

    # 获取当前音色
    voice = getattr(conn.tts, "voice", "default")
    if not voice:
        voice = "default"

    # 唤醒回复预设（面板 wakeup_replies）：键缺失走老行为；enable=false 不播回复
    # （唤醒词当作普通话语交给 LLM）；enable=true 按健康状态选句，播对应的缓存音频。
    # 缓存未命中时后台刷新、下次唤醒可用；本次若健康（healthy）走老随机回复兜底，
    # 若已记录故障（非 healthy）则不播随机句——「我在」类话术会谎报正常，而
    # 对应故障句的音频刷新要调 TTS，离线时永远失败，随机句就成了永久误导。
    # 此时唤醒词交给 LLM 既有链路：调用失败会上报健康，后续唤醒保持沉默不撒谎。
    replies, enabled = _wakeup_replies_config(conn)
    if replies is not None:
        if not enabled:
            return False
        status = get_status()
        text = replies[status]
        file_path = _get_preset_reply(status, text, voice)
        if file_path:
            await _play_wakeup_reply(conn, file_path, text)
            return True
        if not _wakeup_reply_lock.locked():
            _spawn(refresh_wakeup_reply_cache(conn), "wakeup-reply-cache")
        if status != "healthy":
            conn.logger.bind(tag=TAG).info(
                f"唤醒回复预设缓存未命中且状态异常({status})，本次不播随机句"
            )
            return False

    # 老行为：随机缓存回复（wakeup_replies 未配置时保持与现在一致）
    response = wakeup_words_config.get_wakeup_response(voice)
    if not response or not response.get("file_path"):
        response = {
            "voice": "default",
            "file_path": "config/assets/wakeup_words_short.wav",
            "time": 0,
            "text": "我在这里哦！",
        }

    await _play_wakeup_reply(conn, response.get("file_path"), response.get("text"))

    # 检查是否需要更新唤醒词回复
    if time.time() - response.get("time", 0) > WAKEUP_CONFIG["refresh_time"]:
        if not _wakeup_response_lock.locked():
            _spawn(wakeupWordsResponse(conn), "wakeup-response-refresh")
    return True


async def _finish_wakeup_reply(conn: "ConnectionHandler"):
    """音频发完后补 stop，不阻塞接收循环"""
    try:
        await sendAudioMessage(conn, SentenceType.LAST, [], None)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        conn.logger.bind(tag=TAG).error(f"唤醒词回复收尾失败: {e}")


async def wakeupWordsResponse(conn: "ConnectionHandler"):
    if not conn.tts:
        return

    try:
        # 尝试获取锁，如果获取不到就返回
        if not await _wakeup_response_lock.acquire():
            return

        # 从预定义回复列表中随机选择一个回复
        result = random.choice(WAKEUP_CONFIG["responses"])
        if not result or len(result) == 0:
            return

        # 生成TTS音频
        tts_result = await asyncio.to_thread(conn.tts.to_tts, result)
        if not tts_result:
            return

        # 获取当前音色
        voice = getattr(conn.tts, "voice", "default")

        # 文件路径直转目标采样率 wav，跳过 Opus 往返
        if isinstance(tts_result, str):
            wav_bytes = await asyncio.to_thread(
                audio_file_to_wav_bytes, tts_result, conn.sample_rate
            )
        elif getattr(conn, "audio_format", "opus") == "pcm":
            # PCM 客户端的 to_tts 返回裸 PCM 帧
            wav_bytes = pcm_to_wav(conn, tts_result, conn.sample_rate)
        else:
            wav_bytes = opus_datas_to_wav_bytes(
                tts_result, sample_rate=conn.sample_rate
            )
        file_path = wakeup_words_config.generate_file_path(voice)
        with open(file_path, "wb") as f:
            f.write(wav_bytes)
        # 更新配置
        wakeup_words_config.update_wakeup_response(voice, file_path, result)
        # 预编码新文件，下次唤醒直接命中缓存
        await audio_to_conn_data(conn, file_path)
    finally:
        # 确保在任何情况下都释放锁
        if _wakeup_response_lock.locked():
            _wakeup_response_lock.release()


async def preheat_wakeup_audio_cache():
    """启动时预热唤醒词音频的 16k Opus 缓存（PCM 采样率未知，首次现解码）"""
    # tts 未初始化，按常见音色预热
    preheat_voices = ["default", "female-shaonv", "male-qn-jingying"]
    fallback_path = "config/assets/wakeup_words_short.wav"
    for voice in preheat_voices:
        file_path = fallback_path
        try:
            response = wakeup_words_config.get_wakeup_response(voice)
            if response and response.get("file_path"):
                file_path = response["file_path"]
            await audio_to_data(file_path, use_cache=True)
        except Exception as e:
            _wakeup_logger.bind(tag=TAG).warning(
                f"预热 voice={voice} 失败: {e}"
            )
