import { Navigate, Route, Routes } from "react-router";
import { useSession } from "./api/session";
import { ChatPage } from "./chat/ChatPage";
import { GenieProvider } from "./chat/GenieProvider";
import { AuthPage } from "./pages/AuthPage";
import { MenuPage } from "./pages/MenuPage";
import { OrderPage } from "./pages/OrderPage";
import { OrdersPage } from "./pages/OrdersPage";
import { ProfilePage } from "./pages/ProfilePage";
import { RestaurantsPage } from "./pages/RestaurantsPage";
import { Header } from "./components/Header";
import { Scene } from "./scene/Scene";
import { useShift } from "./scene/shift";

export function App() {
  const session = useSession();
  const { shift, choice, choose } = useShift();

  return (
    <>
      <Scene />
      <Header signedIn={session !== null} choice={choice} onChoose={choose} />
      {session ? (
        <GenieProvider>
          <Routes>
            <Route path="/" element={<ChatPage shift={shift} />} />
            <Route path="/restaurants" element={<RestaurantsPage />} />
            <Route path="/restaurants/:id" element={<MenuPage />} />
            <Route path="/orders" element={<OrdersPage />} />
            <Route path="/orders/:id" element={<OrderPage />} />
            <Route path="/profile" element={<ProfilePage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </GenieProvider>
      ) : (
        <AuthPage shift={shift} />
      )}
    </>
  );
}
