import { BrowserRouter, Routes, Route } from "react-router-dom";
import Layout from "./components/Layout";
import Overview from "./pages/Overview";
import LiveMap from "./pages/LiveMap";
import Forecasting from "./pages/Forecasting";
import Repositioning from "./pages/Repositioning";
import Vehicles from "./pages/Vehicles";
import SimLab from "./pages/SimLab";
import Models from "./pages/Models";
import Settings from "./pages/Settings";

export const ROUTES = [
  ["/", Overview], ["/map", LiveMap], ["/forecast", Forecasting], ["/repositioning", Repositioning],
  ["/vehicles", Vehicles], ["/lab", SimLab], ["/models", Models], ["/settings", Settings],
];

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          {ROUTES.map(([p, C]) => <Route key={p} path={p} element={<C />} />)}
          <Route path="*" element={<Overview />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
