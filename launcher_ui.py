"""Professional launcher UI for gesture control app."""

from __future__ import annotations

import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

from calibration_manager import CalibrationManager


class GestureControlLauncher:
    def __init__(self):
        self._root = tk.Tk()
        self._root.title("Gesture Control Center")
        self._root.geometry("560x420")
        self._root.configure(bg="#101420")
        self._root.resizable(False, False)

        self._control_process: subprocess.Popen | None = None
        self._calib_process: subprocess.Popen | None = None

        self._user_var = tk.StringVar(value="default")
        self._draw_mode_var = tk.BooleanVar(value=False)
        self._status_var = tk.StringVar(value="Ready")

        self._build_ui()
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        title = tk.Label(
            self._root,
            text="Hand Gesture Control",
            font=("Segoe UI", 20, "bold"),
            fg="#F5F7FF",
            bg="#101420",
        )
        title.pack(pady=(22, 8))

        subtitle = tk.Label(
            self._root,
            text="Professional Control Panel",
            font=("Segoe UI", 11),
            fg="#9AA4C2",
            bg="#101420",
        )
        subtitle.pack(pady=(0, 16))

        user_frame = tk.Frame(self._root, bg="#101420")
        user_frame.pack(pady=(0, 14))
        tk.Label(
            user_frame,
            text="User profile:",
            font=("Segoe UI", 11),
            fg="#D7DDF0",
            bg="#101420",
        ).pack(side=tk.LEFT, padx=(0, 8))
        tk.Entry(
            user_frame,
            textvariable=self._user_var,
            width=24,
            font=("Segoe UI", 11),
            bg="#1B2235",
            fg="#F5F7FF",
            insertbackground="#F5F7FF",
            relief=tk.FLAT,
        ).pack(side=tk.LEFT)

        tk.Checkbutton(
            self._root,
            text="Start in Draw mode",
            variable=self._draw_mode_var,
            font=("Segoe UI", 10),
            fg="#D7DDF0",
            bg="#101420",
            activebackground="#101420",
            activeforeground="#D7DDF0",
            selectcolor="#1B2235",
        ).pack(pady=(0, 12))

        actions = tk.Frame(self._root, bg="#101420")
        actions.pack(pady=8)

        self._btn_start = self._make_button(actions, "Start Control", self.start_control, "#1E9E63")
        self._btn_start.grid(row=0, column=0, padx=10, pady=8)

        self._btn_stop = self._make_button(actions, "Stop Control", self.stop_control, "#B84A5C")
        self._btn_stop.grid(row=0, column=1, padx=10, pady=8)

        self._btn_design = self._make_button(
            actions, "Design Custom Gesture", self.design_custom_gesture, "#4B7BEC"
        )
        self._btn_design.grid(row=1, column=0, padx=10, pady=8)

        self._btn_delete = self._make_button(actions, "Delete Gesture", self.delete_gesture, "#7D5FFF")
        self._btn_delete.grid(row=1, column=1, padx=10, pady=8)

        self._btn_exit = self._make_button(actions, "Extra Stop / Exit App", self._on_close, "#3C445E")
        self._btn_exit.grid(row=2, column=0, columnspan=2, padx=10, pady=10)

        self._status = tk.Label(
            self._root,
            textvariable=self._status_var,
            font=("Segoe UI", 10),
            fg="#DDE3F4",
            bg="#111A2D",
            relief=tk.FLAT,
            padx=12,
            pady=10,
            anchor="w",
            width=58,
        )
        self._status.pack(padx=18, pady=(14, 10), fill=tk.X)

        hint = tk.Label(
            self._root,
            text="Tip: Calibrate after adding or changing gestures.",
            font=("Segoe UI", 9),
            fg="#8E97B3",
            bg="#101420",
        )
        hint.pack()

    def _make_button(self, parent, text, command, bg):
        return tk.Button(
            parent,
            text=text,
            command=command,
            width=24,
            height=2,
            bg=bg,
            fg="#FFFFFF",
            activebackground=bg,
            activeforeground="#FFFFFF",
            bd=0,
            relief=tk.FLAT,
            font=("Segoe UI", 10, "bold"),
            cursor="hand2",
        )

    def _script_path(self) -> str:
        return str(Path(__file__).with_name("main.py"))

    def _profile(self) -> str:
        p = self._user_var.get().strip()
        return p or "default"

    @staticmethod
    def _running(proc: subprocess.Popen | None) -> bool:
        return proc is not None and proc.poll() is None

    def start_control(self):
        if self._running(self._control_process):
            self._status_var.set("Control already running.")
            return
        if self._running(self._calib_process):
            self._status_var.set("Stop calibration before starting control.")
            messagebox.showwarning(
                "Camera Busy",
                "Calibration is running and using the camera.\n"
                "Please close calibration first.",
            )
            return

        cmd = [sys.executable, self._script_path(), "--run-control", "--user", self._profile()]
        if self._draw_mode_var.get():
            cmd.append("--draw-mode")
        self._control_process = subprocess.Popen(cmd)
        self._status_var.set("Control started.")

    def stop_control(self):
        if not self._running(self._control_process):
            self._status_var.set("Control is not running.")
            return

        self._control_process.terminate()
        self._status_var.set("Control stopped.")

    def design_custom_gesture(self):
        if self._running(self._calib_process):
            self._status_var.set("Calibration already running.")
            return
        if self._running(self._control_process):
            self._status_var.set("Stop control before calibration.")
            messagebox.showwarning(
                "Camera Busy",
                "Control mode is running and using the camera.\n"
                "Please stop control first.",
            )
            return

        self._calib_process = subprocess.Popen(
            [
                sys.executable,
                self._script_path(),
                "--calibrate",
                "--user",
                self._profile(),
                "--debug",
            ]
        )
        self._status_var.set("Calibration started.")

    def delete_gesture(self):
        profile = self._profile()
        cm = CalibrationManager()
        names = cm.list_gestures(profile)
        if not names:
            messagebox.showinfo("Delete Gesture", "No gestures found for this profile.")
            return

        dialog = tk.Toplevel(self._root)
        dialog.title("Delete Gesture")
        dialog.geometry("360x360")
        dialog.configure(bg="#161D2F")
        dialog.resizable(False, False)

        tk.Label(
            dialog,
            text=f"Profile: {profile}",
            bg="#161D2F",
            fg="#DCE4FF",
            font=("Segoe UI", 10, "bold"),
        ).pack(pady=(12, 8))

        listbox = tk.Listbox(
            dialog,
            selectmode=tk.MULTIPLE,
            font=("Segoe UI", 10),
            bg="#0F1422",
            fg="#EAF0FF",
            selectbackground="#3D67D9",
            width=30,
            height=12,
        )
        for n in names:
            listbox.insert(tk.END, n)
        listbox.pack(pady=8)

        def confirm_delete():
            sel = listbox.curselection()
            if not sel:
                return
            chosen = [listbox.get(i) for i in sel]
            if not messagebox.askyesno("Confirm", f"Delete gestures: {chosen}?"):
                return
            deleted = 0
            for g in chosen:
                if cm.delete_gesture(profile, g):
                    deleted += 1
            self._status_var.set(f"Deleted {deleted} gesture(s) from '{profile}'.")
            dialog.destroy()

        tk.Button(
            dialog,
            text="Delete Selected",
            command=confirm_delete,
            bg="#B84A5C",
            fg="#FFFFFF",
            bd=0,
            relief=tk.FLAT,
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=8,
        ).pack(pady=10)

    def _on_close(self):
        if self._running(self._control_process):
            self._control_process.terminate()
        if self._running(self._calib_process):
            self._calib_process.terminate()
        self._root.destroy()

    def run(self):
        self._root.mainloop()


def run_launcher():
    GestureControlLauncher().run()
