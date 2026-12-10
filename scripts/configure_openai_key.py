"""Interactive, hidden entry of an existing key into Windows user environment.

No key is accepted in command-line arguments, printed, or written to project
files. Run locally in a visible console; the user explicitly confirms storage.
"""
from __future__ import annotations

import getpass
import os


def console_main():
    print('FocusBuddy - connect your existing OpenAI API key')
    print('The key will be saved only as the Windows USER environment variable OPENAI_API_KEY.')
    print('It will NOT be saved in project files or sent to this chat. Input is hidden.')
    print('This is a local setup step and does not upload camera images.')
    if os.name != 'nt':
        print('This helper is for Windows. Configure OPENAI_API_KEY in your shell environment.')
        return
    if input('Save your existing key to that environment variable? Type YES to continue: ').strip().lower() not in ('yes', 'y'):
        print('Canceled. No changes made.')
        return
    import winreg
    try:
        secret = getpass.getpass('Paste API key here (hidden), then press Enter: ').strip()
        if not secret.startswith('sk-') or len(secret) < 25 or any(char.isspace() for char in secret):
            print('The input does not look like an API key. Nothing was saved.')
            return
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, 'Environment', 0, winreg.KEY_SET_VALUE) as handle:
            winreg.SetValueEx(handle, 'OPENAI_API_KEY', 0, winreg.REG_SZ, secret)
        os.environ['OPENAI_API_KEY'] = secret
        secret = None
        print('Done: OPENAI_API_KEY is configured for your Windows user.')
        print('Return to the chat and reply: configured. You may close this window.')
    except (EOFError, KeyboardInterrupt):
        print('\nCanceled.')
    except Exception:
        # Never render an exception that could include an input value.
        print('Could not save the environment variable. No key value is displayed.')


def main():
    if os.name != 'nt':
        console_main()
        return
    import tkinter as tk
    from tkinter import messagebox
    import winreg
    root = tk.Tk()
    root.title('FocusBuddy - OpenAI API Key')
    root.geometry('650x265')
    root.resizable(False, False)
    root.attributes('-topmost', True)
    tk.Label(root, text='连接你已经创建的 API 密钥', font=('Microsoft YaHei UI', 15)).pack(pady=(18, 10))
    tk.Label(root, text='仅保存到 Windows 当前用户环境变量 OPENAI_API_KEY。\n不会写入项目文件或发送到聊天中。',
             font=('Microsoft YaHei UI', 10)).pack()
    entry = tk.Entry(root, show='*', width=65, font=('Consolas', 11))
    entry.pack(pady=16, ipady=5)
    entry.focus_set()
    def save():
        secret = entry.get().strip()
        if not secret.startswith('sk-') or len(secret) < 25 or any(char.isspace() for char in secret):
            messagebox.showerror('未保存', '请输入完整 API 密钥。内容不会显示。', parent=root)
            return
        try:
            with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, 'Environment', 0, winreg.KEY_SET_VALUE) as handle:
                winreg.SetValueEx(handle, 'OPENAI_API_KEY', 0, winreg.REG_SZ, secret)
            entry.delete(0, tk.END)
            secret = None
            messagebox.showinfo('已配置', 'OPENAI_API_KEY 已保存。\n请回到聊天回复“已配置”。', parent=root)
            root.destroy()
        except Exception:
            messagebox.showerror('未保存', '无法保存环境变量；没有显示密钥内容。', parent=root)
    tk.Button(root, text='保存到 Windows 用户环境变量', command=save,
              font=('Microsoft YaHei UI', 11), padx=14, pady=6).pack()
    root.bind('<Return>', lambda event: save())
    root.mainloop()


if __name__ == '__main__': main()
