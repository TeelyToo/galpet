"""选择游戏并启动桌宠、OCR 和陪玩服务。"""

from __future__ import annotations

import logging
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from galpet.config import (
    AppConfig,
    GameProfile,
    load_config,
    save_game_profile,
    suggest_game_profile,
)
from galpet.core.trace import TRACE
from galpet.interaction import InteractionDirector
from galpet.live import LiveService
from galpet.llm.client import LLMClient
from galpet.memory.context import ContextComposer
from galpet.memory.store import Store
from galpet.memory.worker import MemoryWorker
from galpet.ocr_process import OCRProcessManager
from galpet.recording import PreparedPlayback, consume_intro_request, load_intro
from galpet.runtime import persist_stream, prepare_store, warm_up_llm
from galpet.ui.polished_pet import CHATTINESS_LABELS, PetSpeechSink, PetWindow
from galpet.voice import VoiceService, build_voice

log = logging.getLogger(__name__)


class UiController:
    def __init__(
        self, config: AppConfig, store: Store,
        director: InteractionDirector | None,
        worker: MemoryWorker | None,
        ui_queue: queue.Queue,
        voice: VoiceService | None = None,
        ocr: OCRProcessManager | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.director = director
        self.worker = worker
        self.ui_queue = ui_queue
        self.voice = voice
        self.ocr = ocr
        self.pet: PetWindow | None = None
        self.service: LiveService | None = None
        self.active: dict | None = None
        self.retired: list[dict] = []
        self._closed = False
        self._ocr_selector = None
        self.recording: PreparedPlayback | None = None
        self.recording_mode = False

    def attach(self, pet: PetWindow, service: LiveService | None) -> None:
        self.pet = pet
        self.service = service

    def make_sink(self, game_id: str):
        base = PetSpeechSink(self.ui_queue, game_id)
        return self.voice.wrap(base) if self.voice is not None else base

    # ------------------------------------------------------------------ actions
    def _cancel_active(self) -> None:
        if self.active is None:
            return
        active, self.active = self.active, None
        active["stream"].cancel()
        persist_stream(self.store, active["game_id"], active["branch_id"],
                       "user", active["stream"])
        # 播放线程可能正在从 interrupt 返回，下一次 tick 再收尾，避免丢失正在显示的句子。
        self.retired.append(active)

    def ask(self, text: str) -> None:
        text = text.strip()
        if not text or self.pet is None:
            return
        if self.director is None:
            self.pet.show_error("未配置 API Key")
            return
        self.end_recording()
        game_id = self.config.game.id
        self._cancel_active()
        if self.service is not None:
            self.service.set_paused(True)
            self.service.cancel_streams()
        branch_id = self.store.ensure_branch(game_id, "main")
        stream = self.director.start(
            game_id, branch_id, trigger_kind="user",
            trigger_reason="玩家主动提问", user_text=text,
            sink=self.make_sink(game_id),
        )
        self.active = {"stream": stream, "game_id": game_id, "branch_id": branch_id}
        self.pet.set_thinking()

    def stop_speaking(self) -> None:
        self.end_recording()
        self._cancel_active()
        if self.service is not None:
            self.service.cancel_streams()
            self.service.set_paused(False)
        self.ui_queue.put(("idle", "", None))

    def play_intro(self) -> None:
        if self.pet is None:
            return
        if self.voice is None:
            self.pet.show_error("语音播放尚未就绪")
            return
        try:
            prepared = load_intro(self.config.data_dir, "fairy")
        except (OSError, ValueError, KeyError) as exc:
            self.pet.show_error(f"预录介绍尚未就绪：{exc}")
            return
        self.end_recording()
        self._cancel_active()
        if self.service is not None:
            self.service.set_paused(True)
            self.service.cancel_streams()
        self.voice.engine.cancel()
        self.recording_mode = True
        self.recording = PreparedPlayback(prepared, PetSpeechSink(self.ui_queue, self.config.game.id),
                                           self.voice.player).start()
        self.pet.show_notice("3 秒后播放介绍，请切回游戏取景。")

    def end_recording(self) -> None:
        if self.recording is not None:
            self.recording.cancel()
            self.recording = None
        if self.recording_mode and self.service is not None:
            self.service.set_paused(False)
        self.recording_mode = False

    def on_live_finished(self, game_id: str) -> None:
        # live 线程不能直接碰 Tk，投递到 UI 队列。
        if self.active is None:
            self.ui_queue.put(("idle", game_id, None))

    def toggle_ocr(self) -> None:
        if self.ocr is None:
            if self.pet is not None:
                self.pet.show_error("没有启用的 OCR 游戏")
            return
        enabled = self.ocr.toggle()
        if self.pet is not None:
            self.pet.show_notice("OCR 已开启" if enabled else "OCR 已暂停")

    def restart_ocr(self) -> None:
        if self.ocr is None:
            if self.pet is not None:
                self.pet.show_error("没有启用的 OCR 游戏")
            return
        self.ocr.restart()
        if self.pet is not None:
            self.pet.show_notice("OCR 采集器正在重启")

    def ocr_status(self) -> str:
        return self.ocr.status_text() if self.ocr is not None else "OCR：未配置"

    def select_ocr_region(self) -> None:
        game = self.config.game
        if game is None or self.pet is None or self._ocr_selector is not None:
            return
        from galpet.ui.ocr_region import OCRRegionSelector

        def finished(region):
            self._ocr_selector = None
            if region is None:
                self.pet.show_notice("已取消框选，保留原识别区域")
                return
            try:
                self.ocr.control.set_region(game.id, region)
            except OSError as exc:
                self.pet.show_error(f"识别区域保存失败：{exc}")
                return
            self.pet.show_notice(f"「{game.title}」识别区域已独立保存，切回游戏后生效")

        try:
            current_region, _ = self.ocr.control.get_region(game.id)
            self._ocr_selector = OCRRegionSelector(
                self.pet.root, game.process, finished,
                game_title=game.title, current_region=current_region,
            )
        except (OSError, ValueError, tk.TclError) as exc:
            self.pet.show_error(str(exc))

    def reset_ocr_region(self) -> None:
        game = self.config.game
        if game is None:
            return
        try:
            self.ocr.control.set_region(game.id, None)
        except OSError as exc:
            self.pet.show_error(f"识别区域保存失败：{exc}")
            return
        self.pet.show_notice(f"已恢复「{game.title}」的默认识别区域")

    def set_chattiness(self, level: int) -> None:
        """右键菜单切换主动搭话频率；立即对当前游戏生效。"""
        level = max(1, min(4, int(level)))
        if self.service is not None:
            self.service.set_chattiness(level)
        if self.pet is not None:
            self.pet.show_notice(f"话痨程度：{CHATTINESS_LABELS.get(level, level)}")

    def set_voice_volume(self, volume: float) -> None:
        if self.voice is not None:
            self.voice.player.set_volume(volume)

    # -------------------------------------------------------------------- tick
    def tick(self) -> None:
        if consume_intro_request(self.config.data_dir):
            self.play_intro()
        if self.recording is not None and self.recording.done.is_set():
            if self.recording.error is not None and self.pet is not None:
                self.pet.show_error(str(self.recording.error))
            self.recording = None
            # 介绍播完仍保持录制模式，避免主动搭话打断风景镜头。
        if self.ocr is not None:
            self.ocr.ensure_running()
        for active in self.retired[:]:
            persist_stream(self.store, active["game_id"], active["branch_id"], "user", active["stream"])
            if active["stream"].playback_done:
                self.retired.remove(active)
        if self.active is not None:
            stream = self.active["stream"]
            if stream.done:
                game_id = self.active["game_id"]
                branch_id = self.active["branch_id"]
                persist_stream(self.store, game_id, branch_id, "user", stream)
                if self.worker is not None:
                    self.worker.request(game_id, branch_id, force=True)
                if self.service is not None and not self.recording_mode:
                    self.service.set_paused(False)
                if self.pet is not None:
                    if stream.error is not None:
                        self.pet.show_error(str(stream.error))
                    else:
                        self.pet.set_idle()
                self.active = None
        if self.pet is not None:
            self.pet.root.after(120, self.tick)

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.end_recording()
        self._cancel_active()
        for active in self.retired:
            active["stream"].wait_playback(0.5)
            persist_stream(self.store, active["game_id"], active["branch_id"], "user", active["stream"])
        self.retired.clear()
        if self.ocr is not None:
            self.ocr.close()
        if self.service is not None:
            self.service.stop()
        if self.worker is not None:
            self.worker.stop()
        self.store.close()


def _confirm_add_game(
    parent: tk.Misc, suggested: GameProfile,
) -> GameProfile | None:
    """选中 .exe 后的轻量确认框：预填名称和 ID，直接回车即可保存。"""
    dialog = tk.Toplevel(parent)
    dialog.title("添加游戏")
    dialog.resizable(False, False)
    dialog.transient(parent)

    panel = ttk.Frame(dialog, padding=18)
    panel.pack(fill="both", expand=True)

    ttk.Label(panel, text="主程序").grid(row=0, column=0, sticky="w", pady=(0, 8))
    ttk.Label(panel, text=suggested.process).grid(row=0, column=1, sticky="w", padx=(10, 0), pady=(0, 8))

    ttk.Label(panel, text="游戏名称").grid(row=1, column=0, sticky="w", pady=(0, 8))
    title_var = tk.StringVar(value=suggested.title)
    title_entry = ttk.Entry(panel, textvariable=title_var, width=32)
    title_entry.grid(row=1, column=1, sticky="ew", padx=(10, 0), pady=(0, 8))

    ttk.Label(panel, text="游戏 ID").grid(row=2, column=0, sticky="w", pady=(0, 4))
    id_var = tk.StringVar(value=suggested.id)
    id_entry = ttk.Entry(panel, textvariable=id_var, width=32)
    id_entry.grid(row=2, column=1, sticky="ew", padx=(10, 0), pady=(0, 4))

    ttk.Label(
        panel, text="ID 用于存放该游戏的独立记忆库，通常保持默认即可",
        foreground="#666666",
    ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(0, 12))

    result: GameProfile | None = None

    def submit(_event=None):
        nonlocal result
        title = title_var.get().strip()
        game_id = id_var.get().strip()
        if not title:
            messagebox.showerror("添加游戏", "请填写游戏名称。", parent=dialog)
            title_entry.focus_set()
            return
        result = GameProfile(
            id=game_id,
            title=title,
            process=suggested.process,
            ocr_profile=suggested.ocr_profile,
        )
        dialog.destroy()

    buttons = ttk.Frame(panel)
    buttons.grid(row=4, column=0, columnspan=2, sticky="e")
    ttk.Button(buttons, text="取消", command=dialog.destroy).pack(side="left", padx=(0, 8))
    ttk.Button(buttons, text="保存并进入", command=submit).pack(side="left")

    dialog.bind("<Return>", submit)
    dialog.bind("<Escape>", lambda _event: dialog.destroy())
    dialog.grab_set()
    title_entry.focus_set()
    title_entry.selection_range(0, tk.END)
    dialog.wait_window()
    return result


def pick_and_add_game(config: AppConfig, parent: tk.Misc) -> GameProfile | None:
    """弹出 Windows 文件选择框选定游戏 .exe，确认后写入 config.toml 并返回。"""
    exe_path = filedialog.askopenfilename(
        parent=parent,
        title="选择游戏主程序 (.exe)",
        filetypes=[("游戏主程序 (*.exe)", "*.exe"), ("所有文件 (*.*)", "*.*")],
    )
    if not exe_path:
        return None
    try:
        suggested = suggest_game_profile(exe_path, existing_ids=config.games.keys())
    except ValueError as exc:
        messagebox.showerror("添加游戏", str(exc), parent=parent)
        return None

    # 同一进程已配置过时直接复用，避免重复建库。
    for existing in config.games.values():
        if existing.process.lower() == suggested.process.lower():
            messagebox.showinfo(
                "添加游戏",
                f"程序 {existing.process} 已配置为「{existing.title}」，将直接切换到该游戏。",
                parent=parent,
            )
            return existing

    while True:
        profile = _confirm_add_game(parent, suggested)
        if profile is None:
            return None
        try:
            saved = save_game_profile(config.path, profile)
        except (ValueError, OSError) as exc:
            messagebox.showerror("添加游戏", str(exc), parent=parent)
            suggested = profile
            continue
        config.games[saved.id] = saved
        return saved


def choose_game(config: AppConfig, current: str | None = None, parent=None) -> str | None:
    window = tk.Toplevel(parent) if parent is not None else tk.Tk()
    window.title("Galpet")
    window.resizable(False, False)
    if parent is not None:
        window.transient(parent)

    games: list[GameProfile] = []
    panel = ttk.Frame(window, padding=18)
    panel.pack()
    ttk.Label(panel, text="选择要陪玩的游戏，或点击左下角选择游戏 .exe 添加").pack(anchor="w")
    choice = ttk.Combobox(panel, state="readonly", width=46)
    choice.pack(pady=10)
    selected: str | None = None

    buttons = ttk.Frame(panel)
    buttons.pack(fill="x")
    ok_button = ttk.Button(buttons, text="确定")

    def refresh(select_id: str | None = None):
        nonlocal games
        games = list(config.games.values())
        choice["values"] = [f"{game.title} ({game.process})" for game in games]
        if games:
            target = select_id if select_id is not None else current
            idx = next((i for i, game in enumerate(games) if game.id == target), 0)
            choice.current(idx)
            ok_button.state(["!disabled"])
        else:
            choice.set("尚未添加游戏，请点击“添加游戏 (.exe)...”")
            ok_button.state(["disabled"])

    def confirm(_event=None):
        nonlocal selected
        if not games:
            return
        selected = games[choice.current()].id
        window.destroy()

    def add_game():
        nonlocal selected
        added = pick_and_add_game(config, window)
        if added is None:
            return
        refresh(select_id=added.id)
        selected = added.id
        window.destroy()

    ok_button.configure(command=confirm)
    ttk.Button(buttons, text="添加游戏 (.exe)...", command=add_game).pack(side="left")
    ok_button.pack(side="right")
    refresh()

    window.bind("<Return>", confirm)
    window.bind("<Escape>", lambda _event: window.destroy())
    window.grab_set()
    choice.focus_set()
    window.wait_window()
    return selected


def run_ui(config: AppConfig, game_id: str | None = None) -> int:
    if sys.platform == "win32":
        from galpet.ocr_capture import enable_dpi_awareness
        enable_dpi_awareness()
    if game_id is None:
        game_id = choose_game(config)
    llm = LLMClient.from_config(config.llm)
    if llm is None:
        log.info("配置模型地址、名称和 API Key 后可使用陪聊")
    elif config.agent.warmup_on_start and game_id is not None:
        threading.Thread(target=warm_up_llm, args=(llm,), name="llm-warmup", daemon=True).start()
    voice = build_voice(config) if llm and game_id is not None else None
    debug_port = None
    try:
        while game_id is not None:
            # 每次进入/切换会话重新读取配置，确保刚添加的游戏立即生效。
            if config.path.exists():
                config = load_config(config.path)
            session = config.for_session(game_id)
            tail = TRACE.tail(1)
            trace_after = tail[0]["id"] if tail else 0
            game_id, debug_port = run_session(
                session, llm, voice, trace_after=trace_after, debug_port=debug_port,
            )
    finally:
        if voice is not None:
            voice.close(keep_server=config.voice.keep_server_alive)
    return 0


def run_session(config: AppConfig, llm: LLMClient | None,
                voice: VoiceService | None = None, *, trace_after: int = 0,
                debug_port: int | None = None) -> tuple[str | None, int | None]:
    store = prepare_store(config)
    game = config.game
    branch = store.ensure_branch(game.id, "main")
    after_event_id = store.cursor(game.id, branch)[0]
    composer = ContextComposer(config) if llm else None
    worker = MemoryWorker(config, llm) if llm else None
    director = InteractionDirector(config, store, llm, composer, memory_worker=worker) if llm else None
    ocr = OCRProcessManager(config)
    ui_queue: queue.Queue = queue.Queue()
    controller = UiController(config, store, director, worker, ui_queue, voice=voice, ocr=ocr)
    service = LiveService(
        config, director, worker, controller.make_sink, after_event_id=after_event_id,
        on_stream_finished=controller.on_live_finished,
    ) if director is not None else None
    next_game = None
    debug = None

    def switch_game():
        nonlocal next_game
        selected = choose_game(config, game.id, pet.root)
        if selected and selected != game.id:
            next_game = selected
            pet.close()

    def add_game():
        nonlocal next_game
        added = pick_and_add_game(config, pet.root)
        if added is None:
            return
        if added.id != game.id:
            next_game = added.id
            pet.close()
        else:
            pet.show_notice(f"当前已在游戏「{added.title}」中")

    def ensure_debug():
        nonlocal debug
        if debug is None:
            from galpet.ui.debug_server import start_debug_server

            try:
                debug = start_debug_server(config, TRACE, trace_after=trace_after, port=debug_port)
            except OSError:
                log.exception("调试台启动失败")
        return debug

    def open_debug():
        import webbrowser

        server = ensure_debug()
        if server is None:
            pet.show_error("调试台启动失败，请查看本地日志")
        elif not webbrowser.open(server.url):
            pet.show_notice(f"在浏览器打开 {server.url}")

    try:
        pet = PetWindow(
            state_path=config.data_dir / "ui_state.json",
            ui_queue=ui_queue,
            on_ask=controller.ask,
            game_title=game.title,
            on_switch_game=switch_game,
            on_add_game=add_game,
            on_open_debug=open_debug,
            on_toggle_ocr=controller.toggle_ocr,
            on_restart_ocr=controller.restart_ocr,
            on_select_ocr_region=controller.select_ocr_region,
            on_reset_ocr_region=controller.reset_ocr_region,
            get_ocr_status=controller.ocr_status,
            on_chattiness=controller.set_chattiness,
            on_voice_volume=controller.set_voice_volume,
            on_close=controller.shutdown,
            on_stop=controller.stop_speaking,
            on_play_intro=controller.play_intro,
            on_end_recording=controller.end_recording,
            scale=config.ui.pet_scale,
            always_on_top=config.ui.always_on_top,
            chattiness=config.trigger.chattiness,
            voice_volume=config.voice.volume,
            character_name=config.persona.name,
        )
        controller.attach(pet, service)
        controller.set_voice_volume(pet.voice_volume)
        if debug_port is not None:
            ensure_debug()
        if service is not None:
            service.set_chattiness(pet.chattiness)
            service.start()
        ocr.start()
        pet.root.after(120, controller.tick)
        pet.run()
    finally:
        if debug is not None:
            debug.stop()
        controller.shutdown()
    return next_game, debug.httpd.server_port if debug is not None else None
