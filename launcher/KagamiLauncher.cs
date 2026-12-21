using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

namespace Kagami4Actress
{
    internal static class Program
    {
        [STAThread]
        private static int Main(string[] args)
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            bool legacy = false;
            bool consoleMode = false;
            var forwarded = new List<string>();

            foreach (string raw in args)
            {
                if (string.Equals(raw, "--legacy", StringComparison.OrdinalIgnoreCase))
                {
                    legacy = true;
                }
                else if (string.Equals(raw, "--console", StringComparison.OrdinalIgnoreCase))
                {
                    consoleMode = true;
                }
                else
                {
                    forwarded.Add(raw);
                }
            }

            string scriptRel = legacy ? Path.Combine("app", "desktop_tool.py") : Path.Combine("app", "desktop_qt.py");
            string scriptPath = Path.Combine(baseDir, scriptRel);
            if (!File.Exists(scriptPath))
            {
                MessageBox.Show(
                    "未找到入口脚本：\n" + scriptPath,
                    "Kagami4Actress 启动失败",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            string pyw = Path.Combine(baseDir, ".venv", "pythonw.exe");
            string py = Path.Combine(baseDir, ".venv", "python.exe");
            string exePath;
            if (consoleMode)
            {
                exePath = py;
            }
            else if (File.Exists(pyw))
            {
                exePath = pyw;
            }
            else
            {
                exePath = py;
            }

            if (!File.Exists(exePath))
            {
                MessageBox.Show(
                    "未找到虚拟环境 Python 解释器：\n" + exePath + "\n\n请先按 README.md 创建 .venv 环境。",
                    "Kagami4Actress 启动失败",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            var argBuilder = new StringBuilder();
            argBuilder.Append(QuoteArg(scriptPath));
            foreach (string a in forwarded)
            {
                argBuilder.Append(' ');
                argBuilder.Append(QuoteArg(a));
            }

            var psi = new ProcessStartInfo
            {
                FileName = exePath,
                Arguments = argBuilder.ToString(),
                WorkingDirectory = baseDir,
                UseShellExecute = false,
                CreateNoWindow = !consoleMode,
            };

            try
            {
                Process proc = Process.Start(psi);
                if (proc == null)
                {
                    return 1;
                }
                // 仅在显式控制台调试或自动化验收传入 --smoke-gui / --screenshot 时等待退出码
                bool shouldWait = consoleMode || forwarded.Exists(
                    s => string.Equals(s, "--smoke-gui", StringComparison.OrdinalIgnoreCase)
                      || string.Equals(s, "--screenshot", StringComparison.OrdinalIgnoreCase)
                );
                if (shouldWait)
                {
                    proc.WaitForExit();
                    return proc.ExitCode;
                }
                return 0;
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "启动失败：\n" + ex.Message,
                    "Kagami4Actress 启动失败",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }
        }

        private static string QuoteArg(string arg)
        {
            if (string.IsNullOrEmpty(arg))
            {
                return "\"\"";
            }
            bool needsQuotes = arg.IndexOfAny(new[] { ' ', '\t', '"' }) >= 0;
            if (!needsQuotes)
            {
                return arg;
            }
            var sb = new StringBuilder();
            sb.Append('"');
            int backslashes = 0;
            foreach (char c in arg)
            {
                if (c == '\\')
                {
                    backslashes++;
                }
                else if (c == '"')
                {
                    sb.Append('\\', backslashes * 2 + 1);
                    sb.Append('"');
                    backslashes = 0;
                }
                else
                {
                    if (backslashes > 0)
                    {
                        sb.Append('\\', backslashes);
                        backslashes = 0;
                    }
                    sb.Append(c);
                }
            }
            if (backslashes > 0)
            {
                sb.Append('\\', backslashes * 2);
            }
            sb.Append('"');
            return sb.ToString();
        }
    }
}
