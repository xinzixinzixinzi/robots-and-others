"""Desktop launcher: model selection, training queue, cooperative stop, resume and replay."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import uuid

from registry import HERE, ROOT, robots


class Dashboard:
    def __init__(self, root):
        self.root = root
        root.title('MuJoCo 统一训练中心')
        root.geometry('1120x820')
        root.minsize(900, 700)
        self.process = None
        self.messages = queue.Queue()
        self.stop_file = None
        self.log_file = None
        self.current_run = None
        self.close_when_stopped = False
        self.entries = {r['id']: r for r in robots()}
        self.status = tk.StringVar(value='就绪。选机器人 → 选任务 → 开始训练。支持 Ctrl / Shift 多选。')
        self.task = tk.StringVar(value='站稳 / 平衡')
        self.steps = tk.StringVar(value='100000')
        self.envs = tk.StringVar(value='1')
        self.speed = tk.StringVar(value='0.3')
        self.build()
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(150, self.poll)

    def build(self):
        box = ttk.Frame(self.root, padding=12)
        box.pack(fill='both', expand=True)
        ttk.Label(box, text='MuJoCo 统一训练中心', font=('Microsoft YaHei UI', 20, 'bold')).pack(anchor='w')
        ttk.Label(box, text='每个模型独立策略 · 批量顺序训练 · CPU 物理仿真 · 人形展示支撑自动关闭').pack(anchor='w', pady=(4, 10))
        area = ttk.Frame(box)
        area.pack(fill='both', expand=True)
        self.tree = ttk.Treeview(area, columns=('name', 'kind', 'state'), show='tree headings', height=15, selectmode='extended')
        self.tree.heading('#0', text='编号')
        self.tree.column('#0', width=70, stretch=False)
        for name, label, width in [('name', '机器人', 290), ('kind', '类型', 190), ('state', '接入状态', 420)]:
            self.tree.heading(name, text=label)
            self.tree.column(name, width=width)
        types = {'quadruped': '四足', 'wheeled_quadruped': '轮足', 'wheeled_biped': '双轮足',
                 'humanoid': '人形', 'biped': '双足', 'arm': '机械臂'}
        audit = {}
        if (HERE / 'audit.json').exists():
            audit = {r['id']: r for r in json.loads((HERE / 'audit.json').read_text(encoding='utf-8'))['robots']}
        for rid, r in self.entries.items():
            state = '缺少 MJCF / URDF，暂不可训练' if r.get('unavailable') else '已接入'
            if rid == '25' and r.get('unavailable'):
                state = '已转换；待补电机扭矩及膝传动参数'
            if audit.get(rid, {}).get('status') == 'passed' and not r.get('unavailable'):
                state = '环境检查通过'
            if rid == '25' and not r.get('unavailable'):
                state += '（试装参数，需继续校准）'
            self.tree.insert('', 'end', iid=rid, text=rid, values=(r['name'], types.get(r['category'], r['category']), state))
        self.tree.pack(side='left', fill='both', expand=True)
        bar = ttk.Scrollbar(area, orient='vertical', command=self.tree.yview)
        bar.pack(side='right', fill='y')
        self.tree.configure(yscrollcommand=bar.set)
        self.tree.selection_set('5')
        settings = ttk.Frame(box)
        settings.pack(fill='x', pady=10)
        ttk.Label(settings, text='任务').pack(side='left')
        ttk.Combobox(settings, textvariable=self.task, values=['站稳 / 平衡', '向前移动'], state='readonly', width=15).pack(side='left', padx=5)
        for label, variable, width in [('每模型训练步数', self.steps, 11), ('环境副本数', self.envs, 4), ('移动速度 m/s', self.speed, 6)]:
            ttk.Label(settings, text=label).pack(side='left', padx=(10, 3))
            ttk.Entry(settings, textvariable=variable, width=width).pack(side='left')
        buttons = ttk.Frame(box)
        buttons.pack(fill='x')
        for label, command in [('训练所选', self.train_selected), ('训练全部可用', self.train_all),
                               ('全部短测', self.smoke), ('环境检查', self.audit),
                               ('停止并保存', self.stop)]:
            ttk.Button(buttons, text=label, command=command).pack(side='left', padx=(0, 6))
        ttk.Label(box, text='机械臂自动使用末端目标任务。全部短测只验证流程，不代表学会运动。多副本会增加内存占用。').pack(anchor='w', pady=(6, 2))
        saved = ttk.Frame(box)
        saved.pack(fill='x', pady=6)
        ttk.Label(saved, text='已有训练').pack(side='left')
        self.run_var = tk.StringVar()
        self.run_box = ttk.Combobox(saved, textvariable=self.run_var, state='readonly', width=48)
        self.run_box.pack(side='left', fill='x', expand=True, padx=6)
        for label, command in [('刷新', self.refresh_runs), ('续训', self.resume), ('评估', self.evaluate),
                               ('窗口回放', self.play), ('选择目录', self.browse)]:
            ttk.Button(saved, text=label, command=command).pack(side='left', padx=2)
        self.refresh_runs()
        ttk.Label(box, textvariable=self.status, wraplength=1050).pack(anchor='w', pady=5)
        self.progress = ttk.Progressbar(box, mode='determinate')
        self.progress.pack(fill='x')
        self.log = tk.Text(box, height=12, bg='#17202b', fg='#dbe5ef', font=('Consolas', 10), wrap='word')
        self.log.pack(fill='both', expand=True, pady=(8, 0))

    def refresh_runs(self):
        regular = sorted((HERE / 'runs').glob('*/latest.json'), key=lambda p: p.stat().st_mtime, reverse=True)
        smoke = sorted((HERE / 'smoke_runs').glob('*/latest.json'), key=lambda p: p.stat().st_mtime, reverse=True)
        paths = regular + smoke
        self.run_paths = {str(p.parent.relative_to(HERE)): p.parent for p in paths}
        self.run_box['values'] = list(self.run_paths)
        if self.run_var.get() not in self.run_paths and paths:
            self.run_var.set(next(iter(self.run_paths)))

    def browse(self):
        path = filedialog.askdirectory(initialdir=HERE / 'runs', title='选择训练或检查点目录')
        if path:
            self.run_paths[path] = Path(path)
            self.run_box['values'] = list(self.run_paths)
            self.run_var.set(path)

    def selected_run(self):
        path = self.run_paths.get(self.run_var.get())
        if path is None:
            messagebox.showinfo('选择训练', '请先选择已有训练，或点击选择目录。')
        return path

    def train_command(self):
        steps, envs, speed = int(self.steps.get()), int(self.envs.get()), float(self.speed.get())
        if steps <= 0 or envs < 1 or envs > 16 or not (-2 <= speed <= 2):
            raise ValueError('步数须大于 0，环境副本须为 1–16，速度须为 -2 到 2 m/s。')
        args = ['train', '--steps', str(steps), '--envs', str(envs), '--speed', str(speed),
                '--task', 'walk' if self.task.get() == '向前移动' else 'stand']
        if envs > 1:
            args.append('--parallel')
        return args

    def train_selected(self):
        ids = [rid for rid in self.tree.selection() if not self.entries[rid].get('unavailable')]
        if not ids:
            messagebox.showinfo('选择模型', '请选择至少一个已接入的机器人。')
            return
        self.start_training(ids)

    def train_all(self):
        self.start_training(['all'])

    def start_training(self, ids):
        try:
            self.launch(self.train_command() + ['--robots', ','.join(ids)])
        except ValueError as exc:
            messagebox.showerror('参数无效', str(exc))

    def smoke(self):
        self.launch(['train', '--robots', 'all', '--steps', '128', '--rollout', '64',
                     '--episode-seconds', '1', '--output', str(HERE / 'smoke_runs')])

    def audit(self):
        self.launch(['audit'])

    def resume(self):
        path = self.selected_run()
        if path:
            try:
                self.launch(self.train_command() + ['--resume', str(path)])
            except ValueError as exc:
                messagebox.showerror('参数无效', str(exc))

    def evaluate(self):
        path = self.selected_run()
        if path:
            self.launch(['eval', str(path)])

    def play(self):
        path = self.selected_run()
        if path:
            self.launch(['play', str(path)])

    def launch(self, args):
        if self.process is not None:
            messagebox.showinfo('任务运行中', '请等待当前任务完成，或先停止并保存。回放窗口可直接关闭。')
            return
        log_dir = HERE / 'logs'
        log_dir.mkdir(exist_ok=True)
        job = uuid.uuid4().hex[:10]
        self.stop_file = log_dir / f'{job}.stop'
        if args[0] == 'train':
            args += ['--stop-file', str(self.stop_file)]
        self.log_file = (log_dir / f'{job}.log').open('w', encoding='utf-8')
        self.current_run = None
        self.progress['value'] = 0
        self.status.set('正在启动：' + ' '.join(args[:5]))
        python = Path(sys.executable).with_name('python.exe')
        self.process = subprocess.Popen([str(python), '-X', 'utf8', '-u', str(HERE / 'train.py'), *args],
                                        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        encoding='utf-8', errors='replace', creationflags=subprocess.CREATE_NO_WINDOW)
        def read_output(proc):
            for line in proc.stdout:
                self.messages.put(line)
            proc.stdout.close()
        threading.Thread(target=read_output, args=(self.process,), daemon=True).start()

    def stop(self):
        if self.process and self.stop_file:
            self.stop_file.touch()
            self.status.set('已请求停止训练；将在当前仿真步结束后保存。评估请等待结束，回放请关闭仿真窗口。')

    def poll(self):
        for _ in range(150):
            try:
                line = self.messages.get_nowait()
            except queue.Empty:
                break
            self.log.insert('end', line)
            self.log.see('end')
            if int(self.log.index('end-1c').split('.')[0]) > 1500:
                self.log.delete('1.0', '400.0')
            if self.log_file:
                self.log_file.write(line)
                self.log_file.flush()
            if line.startswith('RUN_DIR='):
                self.current_run = Path(line.strip().split('=', 1)[1])
        if self.current_run and (self.current_run / 'status.json').exists():
            try:
                data = json.loads((self.current_run / 'status.json').read_text(encoding='utf-8'))
                self.status.set(f"模型 {data['robot']} · {data['state']} · {data['steps']:,} / {data['target_steps']:,} 步")
                self.progress['value'] = min(100., 100. * data['steps'] / max(1, data['target_steps']))
            except (OSError, ValueError, KeyError):
                pass
        if self.process and self.process.poll() is not None and self.messages.empty():
            code = self.process.returncode
            self.process = None
            self.current_run = None
            self.status.set('任务结束，结果已保存。' if code == 0 else f'任务失败（退出码 {code}），请查看日志。')
            if self.log_file:
                self.log_file.close()
                self.log_file = None
            self.refresh_runs()
            if self.close_when_stopped:
                self.root.destroy()
                return
        self.root.after(150, self.poll)

    def close(self):
        if self.process:
            self.close_when_stopped = True
            self.stop()
        else:
            self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    Dashboard(root)
    root.mainloop()
