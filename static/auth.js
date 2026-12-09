(() => {
    const nativeFetch = window.fetch.bind(window);

    // Shared page helpers: parse a JSON body without throwing on HTML/plain-text error pages,
    // and turn FastAPI error details (a string, or a list of validation errors) into text.
    window.readJson = async (response) => {
        try {
            return await response.json();
        } catch {
            return {};
        }
    };
    window.errorText = (result, fallback) => {
        const detail = result && result.detail;
        if (typeof detail === "string") return detail;
        if (Array.isArray(detail)) return detail.map((item) => item.msg || String(item)).join("; ");
        return fallback;
    };
    let loginPanel;
    let loginStatus;
    let logoutButton;

    function showLogin(message = "") {
        if (!loginPanel) return;
        loginPanel.hidden = false;
        loginStatus.textContent = message;
        document.getElementById("adminUsername").focus();
    }

    function setAuthenticated(authenticated) {
        loginPanel.hidden = authenticated;
        if (logoutButton) logoutButton.hidden = !authenticated;
        if (authenticated) {
            loginStatus.textContent = "";
        }
    }

    async function checkSession() {
        try {
            const response = await nativeFetch("/auth/session");
            if (!response.ok) throw new Error("Could not check the sign-in session.");
            const session = await response.json();
            setAuthenticated(session.authenticated);
        } catch (error) {
            showLogin(error.message);
        }
    }

    function addLoginPanel() {
        const style = document.createElement("style");
        style.textContent = `
            #adminLoginPanel {
                position: fixed; inset: 0; z-index: 10000;
                display: grid; place-items: center;
                background: rgba(8, 18, 38, .94);
            }
            #adminLoginPanel[hidden] { display: none; }
            #adminLoginForm {
                display: grid; gap: 12px; width: min(360px, calc(100vw - 40px));
                padding: 28px; border-radius: 12px;
                color: #17243b; background: white; font-family: Arial, sans-serif;
            }
            #adminLoginForm input { box-sizing: border-box; width: 100%; padding: 12px; }
            #adminLoginForm button { padding: 12px; }
            #adminLoginStatus { min-height: 1.3em; color: #a11; }
            #adminLogout {
                position: fixed; z-index: 1000; right: 12px; top: 12px;
                padding: 8px 12px;
            }
        `;
        document.head.append(style);

        loginPanel = document.createElement("section");
        loginPanel.id = "adminLoginPanel";
        loginPanel.hidden = true;
        loginPanel.innerHTML = `
            <form id="adminLoginForm">
                <h2>Teacher sign in</h2>
                <label for="adminUsername">Username</label>
                <input id="adminUsername" name="username" autocomplete="username" required>
                <label for="adminPassword">Password</label>
                <input id="adminPassword" name="password" type="password"
                       autocomplete="current-password" required>
                <button type="submit">Sign in</button>
                <p id="adminLoginStatus" role="status"></p>
            </form>
        `;
        document.body.append(loginPanel);
        loginStatus = document.getElementById("adminLoginStatus");

        document.getElementById("adminLoginForm").addEventListener("submit", async (event) => {
            event.preventDefault();
            const form = event.currentTarget;
            const button = form.querySelector("button");
            button.disabled = true;
            loginStatus.textContent = "";
            try {
                const response = await nativeFetch("/auth/login", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        username: form.elements.username.value,
                        password: form.elements.password.value
                    })
                });
                const result = await window.readJson(response);
                if (!response.ok) throw new Error(window.errorText(result, "Sign in failed."));
                form.reset();
                setAuthenticated(true);
            } catch (error) {
                loginStatus.textContent = error.message || "Sign in failed.";
            } finally {
                button.disabled = false;
            }
        });

        logoutButton = document.createElement("button");
        logoutButton.id = "adminLogout";
        logoutButton.type = "button";
        logoutButton.textContent = "Sign out";
        logoutButton.hidden = true;
        logoutButton.addEventListener("click", async () => {
            try {
                const response = await nativeFetch("/auth/logout", { method: "POST" });
                if (!response.ok) throw new Error("Sign out failed.");
                logoutButton.hidden = true;
                showLogin();
            } catch (error) {
                loginStatus.textContent = error.message;
                showLogin(error.message);
            }
        });
        document.body.append(logoutButton);

        document.addEventListener("auth-required", () => {
            logoutButton.hidden = true;
            showLogin("Your session expired. Please sign in again.");
        });

        return logoutButton;
    }

    const originalFetch = window.fetch;
    window.fetch = async (...args) => {
        const response = await originalFetch.apply(window, args);
        const requestUrl = new URL(args[0] instanceof Request ? args[0].url : args[0], window.location.href);
        if (response.status === 401 && !requestUrl.pathname.startsWith("/auth/")) {
            document.dispatchEvent(new Event("auth-required"));
        }
        return response;
    };

    document.addEventListener("DOMContentLoaded", async () => {
        addLoginPanel();
        await checkSession();
    });
})();
