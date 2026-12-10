// Read-only Firefox focus/service/conversation-title metadata. No chat/body text,
// chat/edit values, conversation URLs, screenshots, input or security changes.
using System;
using System.Collections.Generic;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Automation;

internal static class FocusBuddySidebarProbe {
    [DllImport("user32.dll")] private static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll", CharSet=CharSet.Unicode)]
    private static extern int GetClassName(IntPtr hwnd, StringBuilder name, int size);
    [DllImport("user32.dll")]
    private static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint pid);
    [DllImport("user32.dll")] private static extern IntPtr WindowFromPoint(NativePoint point);
    [DllImport("user32.dll")] private static extern IntPtr GetAncestor(IntPtr hwnd, uint flag);
    [DllImport("user32.dll", SetLastError=true)]
    private static extern IntPtr SetWindowsHookEx(int hook, MouseHook callback, IntPtr module, uint thread);
    [DllImport("user32.dll")] private static extern bool UnhookWindowsHookEx(IntPtr hook);
    [DllImport("user32.dll")] private static extern IntPtr CallNextHookEx(IntPtr hook, int code, IntPtr message, IntPtr data);
    [DllImport("user32.dll")] private static extern int GetMessage(out NativeMessage message, IntPtr hwnd, uint min, uint max);
    [DllImport("user32.dll")] private static extern bool PeekMessage(out NativeMessage message, IntPtr hwnd, uint min, uint max, uint remove);
    [DllImport("user32.dll")] private static extern bool TranslateMessage(ref NativeMessage message);
    [DllImport("user32.dll")] private static extern IntPtr DispatchMessage(ref NativeMessage message);
    [DllImport("user32.dll")] private static extern bool PostThreadMessage(uint thread, uint message, UIntPtr wparam, IntPtr lparam);
    [DllImport("kernel32.dll")] private static extern uint GetCurrentThreadId();
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode)] private static extern IntPtr GetModuleHandle(string name);

    [StructLayout(LayoutKind.Sequential)] private struct NativePoint { public int X; public int Y; }
    [StructLayout(LayoutKind.Sequential)] private struct MouseData {
        public NativePoint Point; public uint Data; public uint Flags; public uint Time; public UIntPtr Extra;
    }
    [StructLayout(LayoutKind.Sequential)] private struct NativeMessage {
        public IntPtr Window; public uint Message; public UIntPtr WParam; public IntPtr LParam;
        public uint Time; public NativePoint Point; public uint Private;
    }
    private delegate IntPtr MouseHook(int code, IntPtr message, IntPtr data);
    private static readonly MouseHook MouseCallbackReference = MouseCallback;
    private static readonly BlockingCollection<Interaction> InteractionQueue = new BlockingCollection<Interaction>(16);
    private static readonly Stopwatch HookClock = Stopwatch.StartNew();
    private static long LastWheelAt = -1000;
    private static NativePoint LastWheelPoint;
    private static long LastWheelWindow = 0;
    private static DateTime LastWheelOutputAt = DateTime.MinValue;
    private static string LastInteractionSurfaceKey = null;
    private static IntPtr MouseHookHandle = IntPtr.Zero;

    private sealed class Interaction {
        public NativePoint Point;
        public IntPtr Window;
        public DateTime At;
        public string Kind;
    }

    private sealed class Metadata {
        public AutomationElement Element;
        public string Id;
        public ControlType Type;
    }

    private sealed class Observation {
        public string Surface = "unknown";
        public string Service = "unknown";
        public string Evidence = "structural_markers_unavailable";
        public string ConversationTitle = "";
        public bool MainWebArea = false;
    }

    private static string RuntimeKey(AutomationElement element) {
        return String.Join(",", element.GetRuntimeId());
    }

    private static string ProviderService(AutomationElement sidebar) {
        // One exact selector in the proven browser-owned sidebar. Do not walk
        // conversation descendants or request any content/text/value patterns.
        Condition providerSelector = new AndCondition(
            new PropertyCondition(AutomationElement.AutomationIdProperty, "provider"),
            new PropertyCondition(AutomationElement.ControlTypeProperty, ControlType.ComboBox));
        AutomationElement provider = sidebar.FindFirst(TreeScope.Descendants, providerSelector);
        if (provider == null) return "unknown";

        // Require the verified browser-owned header branch, with no web
        // Document between it and sidebar. Unsupported layouts stay unknown.
        TreeWalker walker = TreeWalker.RawViewWalker;
        AutomationElement parent = walker.GetParent(provider);
        int documents = 0;
        bool header = false;
        bool trusted = false;
        for (int steps = 0; steps < 20 && parent != null; steps++) {
            if (Automation.Compare(parent, sidebar)) { trusted = header && documents == 0; break; }
            if (parent.Current.ControlType == ControlType.Document) documents++;
            if (parent.Current.AutomationId == "header") header = true;
            if (parent.Current.AutomationId == "browser-container") break;
            parent = walker.GetParent(parent);
        }
        if (!trusted) return "unknown";

        object pattern;
        string label = null;
        if (provider.TryGetCurrentPattern(SelectionPattern.Pattern, out pattern)) {
            AutomationElement[] selection = ((SelectionPattern)pattern).Current.GetSelection();
            if (selection.Length == 1) label = selection[0].Current.Name;
        } else if (provider.TryGetCurrentPattern(ValuePattern.Pattern, out pattern)) {
            // Current Firefox exposes the browser-owned provider ComboBox via
            // ValuePattern, not SelectionPattern. This ONE header value is the
            // chosen service, not a chat input. Never use ValuePattern elsewhere.
            label = ((ValuePattern)pattern).Current.Value;
        }
        return MapProviderService(label);
    }

    private static string MapProviderService(string label) {
        // No raw header label/value is returned, persisted, logged or sent.
        Dictionary<string,string> known = new Dictionary<string,string>(StringComparer.OrdinalIgnoreCase) {
            {"ChatGPT", "chatgpt"}, {"Claude", "claude"}, {"Anthropic Claude", "claude"},
            {"Gemini", "gemini"}, {"Google Gemini", "gemini"},
            {"Copilot", "copilot"}, {"Microsoft Copilot", "copilot"},
            {"Le Chat", "mistral"}, {"Le Chat Mistral", "mistral"},
            {"Mistral", "mistral"}, {"Mistral Vibe", "mistral"},
            {"https://chatgpt.com/", "chatgpt"}, {"https://chat.openai.com/", "chatgpt"},
            {"https://claude.ai/", "claude"}, {"https://gemini.google.com/", "gemini"},
            {"https://copilot.microsoft.com/", "copilot"}, {"https://chat.mistral.ai/", "mistral"},
            {"https://chat.mistral.ai/chat", "mistral"}
        };
        string service;
        return label != null && known.TryGetValue(label, out service) ? service : "unknown";
    }

    private static string NormalizeTitle(string value) {
        if (String.IsNullOrEmpty(value)) return "";
        StringBuilder result = new StringBuilder();
        foreach (char character in value) {
            if (result.Length >= 250) break;
            UnicodeCategory category = Char.GetUnicodeCategory(character);
            bool control = category == UnicodeCategory.Control || category == UnicodeCategory.Format ||
                category == UnicodeCategory.LineSeparator || category == UnicodeCategory.ParagraphSeparator;
            result.Append(control ? ' ' : character);
        }
        if (result.Length > 0 && Char.IsHighSurrogate(result[result.Length - 1])) result.Length--;
        string title = result.ToString().Trim();
        // Document accessibility names can fall back to a URL when no title is
        // provided. Conversation URLs are explicitly outside this metadata scope.
        if (title.StartsWith("https://", StringComparison.OrdinalIgnoreCase) ||
            title.StartsWith("http://", StringComparison.OrdinalIgnoreCase)) return "";
        return title;
    }

    private static string JsonString(string value) {
        StringBuilder output = new StringBuilder("\"");
        foreach (char character in value ?? "") {
            if (character == '"') output.Append("\\\"");
            else if (character == '\\') output.Append("\\\\");
            else if (character < 32 || character > 126) output.Append("\\u" + ((int)character).ToString("x4"));
            else output.Append(character);
        }
        return output.Append('"').ToString();
    }

    private static string SerializeObservation(string surface, string service, string evidence, string title) {
        return "{\"surface\":" + JsonString(surface) + ",\"service\":" + JsonString(service) +
            ",\"evidence\":" + JsonString(evidence) + ",\"conversation_title\":" + JsonString(title) + "}";
    }

    private static bool IsFirefoxWindow(IntPtr foreground) {
        StringBuilder windowClass = new StringBuilder(128);
        GetClassName(foreground, windowClass, windowClass.Capacity);
        uint processId;
        GetWindowThreadProcessId(foreground, out processId);
        using (Process process = Process.GetProcessById((int)processId)) {
            if (windowClass.ToString() != "MozillaWindowClass" ||
                !String.Equals(process.ProcessName, "firefox", StringComparison.OrdinalIgnoreCase)) {
                return false;
            }
        }

        return true;
    }

    private static Observation InspectElement(AutomationElement element, IntPtr foreground) {
        if (element == null) return new Observation();
        TreeWalker walker = TreeWalker.RawViewWalker;
        List<Metadata> ancestors = new List<Metadata>();
        AutomationElement current = element;
        bool reachedForeground = false;
        for (int depth = 0; depth < 40 && current != null; depth++) {
            // Structural properties only. Focused elements/documents may have
            // private names, so do not request their Name or any text/value.
            AutomationElement.AutomationElementInformation info = current.Current;
            ancestors.Add(new Metadata {Element=current, Id=info.AutomationId, Type=info.ControlType});
            if (info.NativeWindowHandle == foreground.ToInt64()) { reachedForeground = true; break; }
            current = walker.GetParent(current);
        }
        if (!reachedForeground) return new Observation {Evidence="focus_not_in_foreground"};

        Observation result = new Observation();
        int outerBranch = -1;
        // Native outer branches take precedence over IDs inside website DOMs.
        for (int index = ancestors.Count - 1; index >= 0; index--) {
            string id = ancestors[index].Id;
            if (id == "tabbrowser-tabpanels" || id == "tabbrowser-tabbox" || id == "sidebar-box") {
                outerBranch = index; break;
            }
        }
        if (outerBranch >= 0 && ancestors[outerBranch].Id != "sidebar-box") {
            result.Surface = "main_tab"; result.Evidence = "focused_main_tab";
            for (int index = 0; index < outerBranch; index++) {
                if (ancestors[index].Type == ControlType.Document) result.MainWebArea = true;
            }
        } else if (outerBranch >= 0) {
            int sidebarIndex = -1;
            for (int index = outerBranch - 1; index >= 0; index--) {
                if (ancestors[index].Id == "sidebar") { sidebarIndex = index; break; }
            }
            if (sidebarIndex >= 0) {
                int documents = 0;
                for (int index = 0; index < sidebarIndex; index++) {
                    if (ancestors[index].Type == ControlType.Document) documents++;
                }
                // Current Firefox has one provider web Document below sidebar;
                // older versions can expose the enclosing AI chrome document too.
                if (documents >= 1) {
                    result.Surface = "sidebar";
                    result.Evidence = "focused_sidebar_service_unknown";
                    result.Service = ProviderService(ancestors[sidebarIndex].Element);
                    if (result.Service != "unknown") {
                        result.Evidence = "focused_sidebar_web_area";
                        int documentBoundary = sidebarIndex;
                        for (int index = sidebarIndex - 1; index >= 0; index--) {
                            if (ancestors[index].Id == "browser-container") { documentBoundary = index; break; }
                        }
                        // Read ONLY the topmost provider Document's title after
                        // native-sidebar focus and exact service are proven. No
                        // focused edit/control names, descendants or body text.
                        for (int index = documentBoundary - 1; index >= 0; index--) {
                            if (ancestors[index].Type == ControlType.Document) {
                                result.ConversationTitle = NormalizeTitle(ancestors[index].Element.Current.Name);
                                break;
                            }
                        }
                    }
                } else {
                    result.Surface = "browser_ui"; result.Evidence = "focused_browser_ui";
                }
            }
        } else {
            foreach (Metadata item in ancestors) {
                if (item.Id == "urlbar" || item.Id == "urlbar-input" || item.Id == "navigator-toolbox") {
                    result.Surface = "browser_ui"; result.Evidence = "focused_browser_ui"; break;
                }
            }
        }

        return result;
    }

    private static Observation Inspect() {
        IntPtr foreground = GetForegroundWindow();
        if (!IsFirefoxWindow(foreground)) return new Observation {Surface="not_firefox", Evidence="not_firefox_foreground"};
        AutomationElement focused = AutomationElement.FocusedElement;
        if (focused == null) return new Observation();
        string focusedId = RuntimeKey(focused);
        Observation result = InspectElement(focused, foreground);
        // Reject stale observations if focus changed while the provider replied.
        AutomationElement latest = AutomationElement.FocusedElement;
        if (GetForegroundWindow() != foreground || latest == null || RuntimeKey(latest) != focusedId) {
            return new Observation {Evidence="focus_not_in_foreground"};
        }
        return result;
    }

    private static string MouseInteractionKind(int message, uint flags) {
        // Never treat hover/movement, keyboard input or injected input as usage.
        if ((flags & 3) != 0) return null;
        if (message == 0x0202 || message == 0x0205 || message == 0x0208 || message == 0x020C) return "mouse_click";
        if (message == 0x020A || message == 0x020E) return "mouse_wheel";
        return null;
    }

    private static IntPtr MouseCallback(int code, IntPtr message, IntPtr data) {
        try {
            if (code >= 0) {
                if (MouseInteractionKind(message.ToInt32(), 0) == null) return CallNextHookEx(MouseHookHandle, code, message, data);
                MouseData mouse = (MouseData)Marshal.PtrToStructure(data, typeof(MouseData));
                string kind = MouseInteractionKind(message.ToInt32(), mouse.Flags);
                if (kind != null) {
                    IntPtr window = GetAncestor(WindowFromPoint(mouse.Point), 2);
                    if (window != IntPtr.Zero && window == GetForegroundWindow()) {
                        // Changed point/window must bypass burst coalescing, so
                        // the first Sidebar -> main-page wheel is never hidden.
                        if (ShouldQueueInteraction(kind, window.ToInt64(), mouse.Point.X, mouse.Point.Y, HookClock.ElapsedMilliseconds)) {
                            InteractionQueue.TryAdd(new Interaction {Point=mouse.Point, Window=window, At=DateTime.UtcNow, Kind=kind});
                        }
                    }
                }
            }
        } catch { }
        // No UIA/COM work, blocking queues, logging or event suppression here.
        return CallNextHookEx(MouseHookHandle, code, message, data);
    }

    private static bool ShouldQueueInteraction(string kind, long window, int x, int y, long now) {
        if (kind != "mouse_wheel") {
            LastWheelAt = -1000; LastWheelWindow = 0;
            return true;
        }
        bool samePoint = window == LastWheelWindow && x == LastWheelPoint.X && y == LastWheelPoint.Y;
        if (samePoint && now - LastWheelAt < 800) return false;
        LastWheelAt = now; LastWheelWindow = window;
        LastWheelPoint = new NativePoint {X=x, Y=y};
        return true;
    }

    private static bool ShouldOutputInteraction(string kind, string surfaceKey, DateTime at) {
        if (kind == "mouse_wheel") {
            if (surfaceKey == LastInteractionSurfaceKey && (at - LastWheelOutputAt).TotalMilliseconds < 800) return false;
            LastWheelOutputAt = at;
        }
        LastInteractionSurfaceKey = surfaceKey;
        return true;
    }

    private static string SerializeInteraction(Observation observed, string kind, DateTime at) {
        string core = SerializeObservation(observed.Surface, observed.Service, "mouse_sidebar_web_area", observed.ConversationTitle);
        return core.Substring(0, core.Length - 1) + ",\"interaction_type\":" + JsonString(kind) +
            ",\"interaction_at_utc\":" + JsonString(at.ToString("yyyy-MM-dd'T'HH:mm:ss.fff'Z'", CultureInfo.InvariantCulture)) + "}";
    }

    private static string ContextEvidence(string surface) {
        if (surface == "main_tab") return "mouse_main_tab_web_area";
        if (surface == "browser_ui") return "mouse_browser_ui";
        if (surface == "not_firefox") return "mouse_not_firefox";
        return null;
    }

    private static string SerializeContext(string surface, string kind, DateTime at) {
        string evidence = ContextEvidence(surface);
        if (evidence == null) return null;
        string core = SerializeObservation(surface, "unknown", evidence, "");
        return core.Substring(0, core.Length - 1) + ",\"interaction_type\":" + JsonString(kind) +
            ",\"interaction_at_utc\":" + JsonString(at.ToString("yyyy-MM-dd'T'HH:mm:ss.fff'Z'", CultureInfo.InvariantCulture)) + "}";
    }

    private static void ProcessInteractions() {
        foreach (Interaction input in InteractionQueue.GetConsumingEnumerable()) {
            try {
                if ((DateTime.UtcNow - input.At).TotalSeconds > 2 || GetForegroundWindow() != input.Window) continue;
                Observation observed;
                if (IsFirefoxWindow(input.Window)) {
                    AutomationElement target = AutomationElement.FromPoint(new System.Windows.Point(input.Point.X, input.Point.Y));
                    observed = InspectElement(target, input.Window);
                    if (observed.Surface == "main_tab" && !observed.MainWebArea) observed.Surface = "browser_ui";
                } else {
                    // Other applications are NEVER inspected through UIA. This
                    // enum-only control frame merely clears stale sidebar state.
                    observed = new Observation {Surface="not_firefox"};
                }
                // Confirm the event's actual target still belongs to the same
                // foreground window; current cursor hover/focus is not evidence.
                if ((DateTime.UtcNow - input.At).TotalSeconds > 2 || GetForegroundWindow() != input.Window ||
                    GetAncestor(WindowFromPoint(input.Point), 2) != input.Window) continue;
                string frame;
                if (observed.Surface == "sidebar" && observed.Service != "unknown" && observed.Evidence == "focused_sidebar_web_area") {
                    frame = SerializeInteraction(observed, input.Kind, input.At);
                } else {
                    frame = SerializeContext(observed.Surface, input.Kind, input.At);
                }
                if (frame == null) continue;
                string wheelKey = observed.Surface + ":" + observed.Service + ":" + observed.ConversationTitle;
                if (!ShouldOutputInteraction(input.Kind, wheelKey, input.At)) continue;
                Console.WriteLine(frame);
                Console.Out.Flush();
            } catch { }
        }
    }

    private static void WatchMouse() {
        uint loopThread = GetCurrentThreadId();
        NativeMessage message;
        PeekMessage(out message, IntPtr.Zero, 0, 0, 0); // Create the thread queue.
        MouseHookHandle = SetWindowsHookEx(14, MouseCallbackReference, GetModuleHandle(null), 0);
        if (MouseHookHandle == IntPtr.Zero) { Console.WriteLine("{\"monitor\":\"unavailable\"}"); return; }
        Thread worker = new Thread(ProcessInteractions);
        worker.IsBackground = true;
        worker.SetApartmentState(ApartmentState.MTA);
        worker.Start();
        Thread lifetime = new Thread(delegate() {
            // The owning receiver closes stdin on stop/crash, so the monitor
            // removes its hook and does not become an orphan input observer.
            try { Console.ReadLine(); } catch { }
            PostThreadMessage(loopThread, 0x0012, UIntPtr.Zero, IntPtr.Zero);
        });
        lifetime.IsBackground = true;
        lifetime.Start();
        try {
            Console.WriteLine("{\"monitor\":\"ready\"}");
            Console.Out.Flush();
            while (GetMessage(out message, IntPtr.Zero, 0, 0) > 0) {
                TranslateMessage(ref message);
                DispatchMessage(ref message);
            }
        } finally {
            UnhookWindowsHookEx(MouseHookHandle);
            InteractionQueue.CompleteAdding();
            worker.Join(500);
        }
    }

    [MTAThread]
    private static void Main(string[] args) {
        if (args.Length == 1 && args[0] == "--watch-mouse") {
            try { WatchMouse(); }
            catch { Console.WriteLine("{\"monitor\":\"unavailable\"}"); }
            return;
        }
        Observation result;
        try { result = Inspect(); }
        catch { result = new Observation {Evidence="probe_unavailable"}; }
        Console.WriteLine(SerializeObservation(result.Surface, result.Service,
            result.Evidence, result.ConversationTitle));
    }
}
