import { createContext, useContext, useEffect, useState } from "react";
import { api, getStoredToken, setStoredToken } from "../services/api";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);
  const [notice, setNotice] = useState("");

  useEffect(() => {
    const handleUnauthorized = () => setUser(null);
    window.addEventListener("auth:unauthorized", handleUnauthorized);
    const token = getStoredToken();
    if (!token) {
      setLoading(false);
      return () => window.removeEventListener("auth:unauthorized", handleUnauthorized);
    }
    api
      .me()
      .then((u) => setUser(u))
      .catch(() => setStoredToken(null))
      .finally(() => setLoading(false));
    return () => window.removeEventListener("auth:unauthorized", handleUnauthorized);
  }, []);

  const login = async (username, password) => {
    setNotice("");
    const data = await api.login(username, password);
    setStoredToken(data.access_token);
    try {
      const me = await api.me();
      setUser(me);
      return me;
    } catch (error) {
      setStoredToken(null);
      throw error;
    }
  };

  const logout = async () => {
    let logoutError = "";
    try {
      await api.logout();
    } catch (error) {
      logoutError = error.message || "The server could not record the logout.";
    } finally {
      setStoredToken(null);
      setUser(null);
    }
    setNotice(logoutError);
  };

  return (
    <AuthContext.Provider value={{ user, loading, login, logout, notice, setNotice }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  return useContext(AuthContext);
}
