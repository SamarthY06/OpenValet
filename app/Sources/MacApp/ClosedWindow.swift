import AppKit

/// A closed window must not keep a live SwiftUI view tree. A hosting view in a window that is
/// off screen still follows the model and redraws with every change, and each of those redraws
/// can hold the main thread for a second at a time waiting for the window server to show a
/// window it is not showing. So the window and its views go when it closes; `show()` builds
/// them again.
@MainActor
enum ClosedWindow {
    /// Empties `window` once it has closed, then calls `forget` (which drops the owner's reference).
    static func drop(_ window: NSWindow, forget: @escaping @MainActor () -> Void) {
        let seen = Token()
        seen.value = NotificationCenter.default.addObserver(forName: NSWindow.willCloseNotification, object: window,
                                                       queue: .main) { [weak window] _ in
            MainActor.assumeIsolated {
                if let t = seen.value { NotificationCenter.default.removeObserver(t) }
                seen.value = nil
                // after the close has finished: AppKit still uses the window while it closes
                DispatchQueue.main.async {
                    window?.contentViewController = nil
                    forget()
                }
            }
        }
    }

    /// The observer's registration, read and cleared on the main thread only.
    private final class Token: @unchecked Sendable { var value: NSObjectProtocol? }
}
