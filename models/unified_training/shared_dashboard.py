"""Shared-scene control panel. One visible MuJoCo world, never a robot queue."""
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox
import uuid

from registry import HERE, ROOT


class SharedDashboard:
    def __init__(self, root, auto_preview=True):
        self.root = root
        root.title('同场景训练 — 所有机器人在一起')
        root.geometry('790x510+20+30')
        self.group = tk.StringVar(value='所有模型')
        self.task = tk.StringVar(value='站稳 / 平衡')
        self.steps = tk.StringVar(value='100000')
        self.status = tk.StringVar(value='正在准备共同场景…')
        self.process = None
        self.kind = None
        self.pending = None
        self.stop_file = None
        self.run = None
        self.messages = queue.Queue()
        self.reader_done = False
        self.closing = False
        self.log_file = None
        box = ttk.Frame(root, padding=15)
        box.pack(fill='both', expand=True)
        ttk.Label(box, text='所有机器人 · 同一个 MuJoCo 场景', font=('Microsoft YaHei UI', 18, 'bold')).pack(anchor='w')
        ttk.Label(box, text='共享地面和物理时间；训练时同时控制场景中的全部可训练机器人。').pack(anchor='w', pady=(7, 12))
        row = ttk.Frame(box)
        row.pack(fill='x')
        for label, var, values, width in [('场景', self.group, ['所有模型', '只看机器狗'], 14),
                                          ('任务', self.task, ['站稳 / 平衡', '向前移动'], 14)]:
            ttk.Label(row, text=label).pack(side='left')
            ttk.Combobox(row, textvariable=var, values=values, state='readonly', width=width).pack(side='left', padx=(6, 15))
        ttk.Label(row, text='训练步数').pack(side='left')
        ttk.Entry(row, textvariable=self.steps, width=10).pack(side='left', padx=6)
        controls = ttk.Frame(box)
        controls.pack(fill='x', pady=12)
        for text, fn in [('打开 / 重置场景', self.preview), ('同场景开始训练', self.train),
                         ('停止并保存', self.stop), ('零动作仿真', self.simulate)]:
            ttk.Button(controls, text=text, command=fn).pack(side='left', padx=(0, 7))
        ttk.Label(box, text='全体：26 个模型同屏，25 个可训练。仅机器狗：15 个同屏，14 个可训练。\n'
                  '25 号是静态展示，待补电机参数；24 号缺少物理模型。初始预览暂停在站姿。').pack(anchor='w')
        saved = ttk.Frame(box)
        saved.pack(fill='x', pady=10)
        self.run_var = tk.StringVar()
        self.run_box = ttk.Combobox(saved, textvariable=self.run_var, state='readonly', width=35)
        self.run_box.pack(side='left', fill='x', expand=True)
        for text, fn in [('刷新', self.refresh), ('继续训练', self.resume), ('全体策略回放', self.play)]:
            ttk.Button(saved, text=text, command=fn).pack(side='left', padx=(5, 0))
        self.refresh()
        ttk.Label(box, textvariable=self.status, wraplength=740).pack(anchor='w', pady=6)
        self.progress = ttk.Progressbar(box, maximum=100)
        self.progress.pack(fill='x')
        self.log = tk.Text(box, height=9, bg='#15212d', fg='#d7e7f5', font=('Consolas', 10), wrap='word')
        self.log.pack(fill='both', expand=True, pady=(8, 0))
        ttk.Label(box, text='画面操作：左键旋转、滚轮缩放、右键平移。关闭仿真窗口会结束当前任务并保存训练。').pack(anchor='w', pady=(7, 0))
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(100, self.poll)
        if auto_preview:
            root.after(200, self.preview)

    def group_id(self):
        return 'dogs' if self.group.get() == '只看机器狗' else 'all'

    def refresh(self):
        paths = sorted((HERE / 'shared_runs').glob('*/latest.json'), key=lambda p: p.stat().st_mtime, reverse=True)
        self.paths = {p.parent.name: p.parent for p in paths}
        self.run_box['values'] = list(self.paths)
        if paths and self.run_var.get() not in self.paths:
            self.run_var.set(paths[0].parent.name)

    def preview(self):
        self.request(['preview', '--group', self.group_id()])

    def simulate(self):
        self.request(['preview', '--group', self.group_id(), '--simulate'])

    def train(self, resume=None):
        try:
            steps = int(self.steps.get())
            if steps <= 0:
                raise ValueError()
        except ValueError:
            messagebox.showerror('步数无效', '请输入大于 0 的整数。')
            return
        args = ['train', '--group', self.group_id(), '--task', 'walk' if self.task.get() == '向前移动' else 'stand',
                '--steps', str(steps), '--live']
        if resume:
            args += ['--resume', str(resume)]
        self.request(args)

    def resume(self):
        if self.run_var.get() in self.paths:
            self.train(self.paths[self.run_var.get()])

    def play(self):
        if self.run_var.get() in self.paths:
            self.request(['play', str(self.paths[self.run_var.get()]), '--live', '--episodes', '1000'])

    def request(self, args):
        if self.process:
            self.pending = args
            self.stop()
            self.status.set('正在结束当前画面；随后打开所选同场景任务。训练会先保存。')
        else:
            self.launch(args)

    def launch(self, args):
        folder = HERE / 'logs'
        folder.mkdir(exist_ok=True)
        token = 'shared-' + uuid.uuid4().hex[:10]
        self.stop_file = folder / (token + '.stop')
        self.log_file = (folder / (token + '.log')).open('w', encoding='utf-8')
        self.run = None
        self.kind = args[0]
        self.reader_done = False
        self.progress['value'] = 0
        self.status.set('正在加载同一个 MuJoCo 大场景…')
        self.process = subprocess.Popen([str(Path(sys.executable).with_name('python.exe')), '-X', 'utf8', '-u',
                    str(HERE / 'shared_train.py'), *args, '--stop-file', str(self.stop_file)],
                    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace',
                    creationflags=subprocess.CREATE_NO_WINDOW)
        def reader(process):
            for line in process.stdout:
                self.messages.put(line)
            process.stdout.close()
            self.messages.put(None)
        threading.Thread(target=reader, args=(self.process,), daemon=True).start()

    def stop(self):
        if self.process and self.stop_file:
            self.stop_file.touch()
            self.status.set('正在停止；训练策略和归一化状态会一起保存。')

    def poll(self):
        for _ in range(200):
            try:
                line = self.messages.get_nowait()
            except queue.Empty:
                break
            if line is None:
                self.reader_done = True
                continue
            self.log.insert('end', line)
            self.log.see('end')
            if int(self.log.index('end-1c').split('.')[0]) > 1200:
                self.log.delete('1.0', '300.0')
            if self.log_file:
                self.log_file.write(line)
                self.log_file.flush()
            if line.startswith('RUN_DIR='):
                self.run = Path(line.strip().split('=', 1)[1])
            if line.startswith('SCENE_READY:'):
                self.status.set('全体场景已打开。点击“同场景开始训练”可边看全体机器人边训练。')
        if self.run and (self.run / 'status.json').exists():
            try:
                status = json.loads((self.run / 'status.json').read_text(encoding='utf-8'))
                self.progress['value'] = min(100., status['steps'] / max(1, status['target_steps']) * 100)
                self.status.set(f"同场景 {status['robots']} 台同时训练 · {status['steps']:,} / {status['target_steps']:,} 步 · 当前存活 {status['alive']}")
            except (OSError, ValueError, KeyError):
                pass
        if self.process and self.process.poll() is not None and self.reader_done:
            code = self.process.returncode
            self.process = None
            self.run = None
            if self.log_file:
                self.log_file.close()
                self.log_file = None
            self.refresh()
            self.status.set('任务结束。训练结果已保存。' if code == 0 else f'任务退出码 {code}，请查看日志。')
            if self.closing:
                self.root.destroy()
                return
            if self.pending:
                args, self.pending = self.pending, None
                self.launch(args)
        self.root.after(100, self.poll)

    def close(self):
        self.pending = None
        if self.process:
            self.closing = True
            self.stop()
        else:
            self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    SharedDashboard(root)
    root.mainloop()
