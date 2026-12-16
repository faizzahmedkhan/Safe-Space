"use client";

import { useState } from "react";
import { useRoute } from "@/lib/route";
import { StationProvider, useStation } from "@/lib/station";
import ActivityView from "./ActivityView";
import Alarms from "./Alarms";
import { NotRunning, SystemNotice } from "./SystemNotice";
import IncidentsView from "./IncidentsView";
import LiveView from "./LiveView";
import SettingsDialog from "./SettingsDialog";
import TopBar from "./TopBar";
import styles from "./App.module.css";

function Shell() {
  const route = useRoute();
  const { link, incidentsLoaded } = useStation();
  const [settings, setSettings] = useState(false);

  return (
    <div className={styles.app}>
      <TopBar view={route.view} onSettings={() => setSettings(true)} />
      <Alarms />
      {incidentsLoaded && <SystemNotice />}
      <main className={styles.main}>
        {!incidentsLoaded ? (
          <NotRunning />
        ) : route.view === "incidents" ? (
          <IncidentsView selected={route.id} />
        ) : route.view === "activity" ? (
          <ActivityView />
        ) : (
          <LiveView cameraId={route.id} />
        )}
      </main>
      <SettingsDialog open={settings} onClose={() => setSettings(false)} online={link === "online"} />
    </div>
  );
}

export default function App() {
  return (
    <StationProvider>
      <Shell />
    </StationProvider>
  );
}
