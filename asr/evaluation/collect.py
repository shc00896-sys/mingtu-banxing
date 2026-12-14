"""Windows local recorder. python -m asr.evaluation.collect --dialogue-root <official D checkout>"""

import argparse
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

from asr.evaluation.collection import Collection


class Recorder:
    def __init__(self, root, store):
        self.root, self.store = root, store
        self.i = next((i for i, r in enumerate(store.rows) if not r.get("status")), 0)
        self.stream = None
        self.buffer = []
        self.pending = None
        self.busy = False
        self.messages = queue.Queue()
        self.notice = tk.StringVar()
        self.prompt = tk.StringVar()
        root.title("明途·伴行 · B 岗录音")
        ttk.Label(root, textvariable=self.prompt, wraplength=540, font=("", 16)).pack(
            padx=22, pady=16
        )
        ttk.Label(root, textvariable=self.notice, wraplength=540).pack()
        bar = ttk.Frame(root)
        bar.pack(padx=12, pady=16)
        for n, (label, func) in enumerate(
            [
                ("录音 / 停止", self.record),
                ("试听", self.play),
                ("保留并下一条", self.accept),
                ("跳过", self.skip),
                ("上一条", lambda: self.move(-1)),
                ("下一条", lambda: self.move(1)),
                ("封存并评测", self.evaluate),
            ]
        ):
            ttk.Button(bar, text=label, command=lambda fn=func: self.call(fn)).grid(
                row=n // 4, column=n % 4, padx=3, pady=4
            )
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.show()
        root.after(150, self.poll)

    def call(self, fn):
        try:
            if self.busy:
                raise ValueError("正在评测，请稍候")
            fn()
        except Exception as exc:
            messagebox.showerror("录音", str(exc), parent=self.root)

    def show(self):
        r = self.store.rows[self.i]
        self.prompt.set(f"{self.i + 1}/{len(self.store.rows)}　{r['text']}")
        state = r.get("status", "未录")
        self.notice.set(
            f"{self.store.folder.name} · {'已封存' if self.store.frozen else state}　录音后可试听；再点录音即可重录。"
        )

    def record(self):
        self.store.check_open()
        if self.stream is not None:
            self.stop()
            self.notice.set("录音结束，可试听、重录或保留。")
            return
        import sounddevice as sd

        self.buffer = []
        self.fault = []

        def capture(data, frames, clock, status):
            if status:
                self.fault.append(str(status))
            self.buffer.append(bytes(data))

        stream = sd.RawInputStream(
            samplerate=16000, channels=1, dtype="int16", callback=capture
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self.pending = None
        self.stream = stream
        self.timer = self.root.after(20000, lambda: self.call(self.record))
        self.notice.set("正在录音，念完点「录音 / 停止」。最长 20 秒。")

    def stop(self):
        if self.stream:
            self.root.after_cancel(self.timer)
            self.stream.stop()
            self.stream.close()
            self.stream = None
            if self.fault:
                raise ValueError(
                    "录音设备报告丢帧，请重录：" + ", ".join(set(self.fault))
                )
            self.pending = b"".join(self.buffer)

    def play(self):
        self.stop()
        import winsound
        import io
        import wave

        if self.pending:
            with io.BytesIO() as data:
                with wave.open(data, "wb") as f:
                    f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    f.writeframes(self.pending)
                winsound.PlaySound(data.getvalue(), winsound.SND_MEMORY)
        elif self.store.rows[self.i].get("wav"):
            winsound.PlaySound(
                str(self.store.folder / self.store.rows[self.i]["wav"]),
                winsound.SND_FILENAME,
            )
        else:
            raise ValueError("请先录音")

    def accept(self):
        self.stop()
        if self.pending is None:
            raise ValueError("请先录音")
        self.store.accept(self.i, self.pending)
        self.advance()

    def advance(self):
        self.pending = None
        pending = [i for i, r in enumerate(self.store.rows) if not r.get("status")]
        if pending:
            self.i = next((i for i in pending if i > self.i), pending[0])
            self.show()
        elif messagebox.askyesno(
            "采集完成", "现在封存并自动比较六种识别方案？", parent=self.root
        ):
            self.evaluate()
        else:
            self.show()

    def skip(self):
        self.stop()
        self.store.skip(self.i)
        self.advance()

    def move(self, delta):
        self.stop()
        if self.pending is not None and not messagebox.askyesno(
            "未保存", "放弃本次未保存的录音？"
        ):
            return
        self.pending = None
        self.i = max(0, min(len(self.store.rows) - 1, self.i + delta))
        self.show()

    def evaluate(self):
        self.stop()
        if self.pending is not None:
            raise ValueError("请先保留本条录音")
        self.store.freeze()
        self.busy = True
        self.notice.set("已封存，正在本地评测六种方案。")

        def worker():
            try:
                self.store.evaluate()
                self.messages.put(
                    "结果已保存到 " + str(self.store.folder / "comparison")
                )
            except Exception as exc:
                self.messages.put("评测失败，可重新点击评测：" + str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def poll(self):
        if not self.messages.empty():
            self.busy = False
            self.notice.set(self.messages.get_nowait())
        self.root.after(150, self.poll)

    def close(self):
        if self.busy:
            return
        self.stop()
        if self.pending is None or messagebox.askyesno(
            "关闭", "放弃未保留的本条录音并关闭？"
        ):
            self.root.destroy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dialogue-root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--speaker")
    p.add_argument("--split", choices=("dev", "test"))
    p.add_argument("--scene", choices=("quiet", "noise"))
    args = p.parse_args()
    root = tk.Tk()
    root.withdraw()
    dialogue = args.dialogue_root or filedialog.askdirectory(
        title="选择正式 D 项目目录（含 dialogue 和 data）"
    )
    out = args.out or filedialog.askdirectory(
        title="选择本地录音总目录，续录选同一目录"
    )
    speaker = args.speaker or simpledialog.askstring(
        "采集", "人员代号，例如 B01。续录沿用原代号。"
    )
    if not (dialogue and out and speaker):
        return
    split = args.split or (
        "test"
        if messagebox.askyesno("分组", "此说话人参加独立测试？选「否」进入开发集。")
        else "dev"
    )
    scene = args.scene or (
        "noise"
        if messagebox.askyesno("环境", "现在有室内背景噪声？选「否」为安静环境。")
        else "quiet"
    )
    try:
        store = Collection(Path(out), speaker, split, scene, Path(dialogue).resolve())
    except Exception as exc:
        messagebox.showerror("采集", str(exc))
        return
    Recorder(root, store)
    root.deiconify()
    root.mainloop()


if __name__ == "__main__":
    main()
