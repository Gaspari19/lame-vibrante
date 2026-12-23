import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os
import json
import csv
import time
from dataclasses import dataclass, asdict

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


# ==========================================================
# MODELE DE DONNEES
# ==========================================================

@dataclass
class BeamParams:
    b: float = 7e-2
    h: float = 2e-3
    L: float = 24.6e-2
    E: float = 10.6e9
    rho: float = 1910.0


@dataclass
class NumParams:
    nx0: int = 20
    dt: float = 1e-5
    T_sim: float = 10.0


@dataclass
class PhysicsParams:
    g: float = 9.81
    signe_bas: float = -1.0


@dataclass
class DampingParams:
    tau: float = 3.0


@dataclass
class PlateauParams:
    active: bool = True
    m: float = 0.02
    x_center: float = 0.1336
    length: float = 0.060


@dataclass
class LoadParams:
    active: bool = True
    m: float = 0.05
    x: float = 0.136


@dataclass
class MagnetParams:
    active: bool = True
    m: float = 0.3e-3
    x: float = 0.24


@dataclass
class ActuatorTimeLaw:
    mode: str = "constant"
    f0: float = 0.0
    t_on: float = 0.0
    t_off: float = 0.02
    freq: float = 10.0
    phase: float = 0.0


@dataclass
class ActuatorParams:
    active: bool = False
    x_center: float = 0.14
    length: float = 0.060
    time_law: ActuatorTimeLaw = None

    def __post_init__(self):
        if self.time_law is None:
            self.time_law = ActuatorTimeLaw()


@dataclass
class DisplayParams:
    animate: bool = False
    plot_every: int = 20


@dataclass
class SimParams:
    beam: BeamParams
    num: NumParams
    physics: PhysicsParams
    damping: DampingParams
    plateau: PlateauParams
    load: LoadParams
    magnet: MagnetParams
    actuator: ActuatorParams
    display: DisplayParams


# ==========================================================
# OUTILS DE SIMULATION
# ==========================================================


def segment_indicator(x, x_center, length, L=None):
    x = np.asarray(x, dtype=float)
    xa = x_center - length / 2.0
    xb = x_center + length / 2.0
    if L is not None:
        xa = max(0.0, xa)
        xb = min(L, xb)
    if xb <= xa:
        raise ValueError("Segment invalide ou hors de la lame.")
    return (x >= xa) & (x <= xb), xa, xb


def mu_base_uniforme(x, mu):
    return mu * np.ones_like(x, dtype=float)



def mu_repartie_contribution(x, m, x_center, length, L=None):
    zone, xa, xb = segment_indicator(x, x_center, length, L=L)
    mu_add = np.zeros_like(x, dtype=float)
    mu_add[zone] += m / (xb - xa)
    return mu_add



def mu_ponctuelle_contribution(x, m, x0):
    dx = np.mean(np.diff(x))
    j0 = int(np.argmin(np.abs(x - x0)))
    mu_add = np.zeros_like(x, dtype=float)
    mu_add[j0] += m / dx
    return mu_add, j0



def charge_repartie_force(x, force_lineique, x_center, length, L=None):
    zone, _, _ = segment_indicator(x, x_center, length, L=L)
    q = np.zeros_like(x, dtype=float)
    q[zone] += force_lineique
    return q



def charge_repartie_poids(x, m, x_center, length, L=None, g=9.81, signe_bas=-1.0):
    zone, xa, xb = segment_indicator(x, x_center, length, L=L)
    q = np.zeros_like(x, dtype=float)
    q[zone] += signe_bas * m * g / (xb - xa)
    return q



def charge_ponctuelle_force(x, F, x0):
    dx = np.mean(np.diff(x))
    j0 = int(np.argmin(np.abs(x - x0)))
    q = np.zeros_like(x, dtype=float)
    q[j0] += F / dx
    return q, j0



def charge_ponctuelle_poids(x, m, x0, g=9.81, signe_bas=-1.0):
    return charge_ponctuelle_force(x, signe_bas * m * g, x0)



def actionneur_f_lineique(t, law: ActuatorTimeLaw):
    if law.mode == "constant":
        return law.f0
    if law.mode == "pulse":
        return law.f0 if (law.t_on <= t <= law.t_off) else 0.0
    if law.mode == "sin":
        return law.f0 * np.sin(2.0 * np.pi * law.freq * t + law.phase)
    return 0.0



def trouver_frequence_resonance(bout, tt):
    dt = tt[1] - tt[0]
    signal = bout - np.mean(bout)
    freqs = np.fft.rfftfreq(len(signal), d=dt)
    spectrum = np.abs(np.fft.rfft(signal))
    idx = np.argmax(spectrum[1:]) + 1 if len(spectrum) > 1 else 0
    return freqs[idx]



def simuler_lame(params: SimParams, measure_x):
    b = params.beam.b
    h = params.beam.h
    L = params.beam.L
    E = params.beam.E
    rho = params.beam.rho

    nx0 = params.num.nx0
    dt = params.num.dt
    T_sim = params.num.T_sim

    g = params.physics.g
    signe_bas = params.physics.signe_bas
    tau = params.damping.tau

    I = b * h**3 / 12.0
    EI = E * I
    mu = rho * b * h

    dx = L / (nx0 - 1)
    x = np.arange(-2 * dx, L + 3 * dx, dx)
    nt = int(np.floor(T_sim / dt))
    tt = np.arange(nt + 1) * dt

    cdamp = 2.0 * mu / tau
    i = np.arange(2, len(x) - 2)

    # ======================================================
    # MASSE LOCALE EFFECTIVE PAR PHASE
    # ======================================================

    # Phase 1 : précharge sans la charge mesurée
    mu_local_pre = mu_base_uniforme(x, mu)

    if params.plateau.active:
        mu_local_pre += mu_repartie_contribution(
            x, params.plateau.m, params.plateau.x_center, params.plateau.length, L
        )

    if params.magnet.active:
        mu_add_mag, _ = mu_ponctuelle_contribution(
            x, params.magnet.m, params.magnet.x
        )
        mu_local_pre += mu_add_mag

    # Phase 2 : on ajoute la masse ponctuelle mesurée
    mu_local_full = mu_local_pre.copy()

    if params.load.active:
        mu_add_load, _ = mu_ponctuelle_contribution(
            x, params.load.m, params.load.x
        )
        mu_local_full += mu_add_load

    beta_local_pre = (cdamp * dt) / (2.0 * mu_local_pre)
    beta_local_full = (cdamp * dt) / (2.0 * mu_local_full)

    # ======================================================
    # FORCES STATIQUES
    # ======================================================

    # Phase 1 : précharge sans la masse mesurée
    f_static_preload = signe_bas * mu * g * np.ones_like(x, dtype=float)

    if params.plateau.active:
        f_static_preload += charge_repartie_poids(
            x, params.plateau.m, params.plateau.x_center, params.plateau.length, L, g, signe_bas
        )

    if params.magnet.active:
        q_mag, _ = charge_ponctuelle_poids(
            x, params.magnet.m, params.magnet.x, g, signe_bas
        )
        f_static_preload += q_mag

    # Phase 2 : on ajoute ensuite uniquement la charge mesurée
    f_static_full = f_static_preload.copy()

    if params.load.active:
        q_load, _ = charge_ponctuelle_poids(
            x, params.load.m, params.load.x, g, signe_bas
        )
        f_static_full += q_load

    q_act_shape = np.zeros_like(x)
    if params.actuator.active:
        q_act_shape = charge_repartie_force(x, 1.0, params.actuator.x_center, params.actuator.length, L)

        # ======================================================
    # CONDITIONS INITIALES
    # ======================================================
    w = np.zeros_like(x)
    w_old = np.zeros_like(x)
    w_new = np.zeros_like(x)

    bout = np.zeros(nt + 1)
    w_history_preview = []

    j_measure = int(np.argmin(np.abs(x - measure_x)))
    preview_stride = max(1, nt // 400)

    # ======================================================
    # PHASE 1 : RELAXATION JUSQU'AU REGIME PERMANENT
    # ======================================================
    nt_pre = nt   # ou mettre un autre temps de précharge si tu veux

    for n in range(nt_pre + 1):
        t = n * dt
        w_new.fill(0.0)

        wxxxx = (
            w[i - 2] - 4.0 * w[i - 1] + 6.0 * w[i]
            - 4.0 * w[i + 1] + w[i + 2]
        ) / dx**4

        f_full = f_static_preload.copy()

        # si tu veux garder l'actionneur pendant la précharge :
        if params.actuator.active:
            fA_t = actionneur_f_lineique(t, params.actuator.time_law)
            f_full += fA_t * q_act_shape

        w_new[i] = (
            2.0 * w[i]
            - (1.0 - beta_local_pre[i]) * w_old[i]
            - (EI * dt**2 / mu_local_pre[i]) * wxxxx
            + (dt**2 / mu_local_pre[i]) * f_full[i]
        ) / (1.0 + beta_local_pre[i])

        w_new[0:2] = 0.0
        w_new[-2] = 2.0 * w_new[-3] - w_new[-4]
        w_new[-1] = 2.0 * w_new[-2] - w_new[-3]

        w_old[:] = w
        w[:] = w_new

    # ======================================================
    # PHASE 2 : SIMULATION PRINCIPALE AVEC LA CHARGE
    # ======================================================
    for n in range(nt + 1):
        t = n * dt
        w_new.fill(0.0)

        wxxxx = (
            w[i - 2] - 4.0 * w[i - 1] + 6.0 * w[i]
            - 4.0 * w[i + 1] + w[i + 2]
        ) / dx**4

        f_full = f_static_full.copy()

        if params.actuator.active:
            fA_t = actionneur_f_lineique(t, params.actuator.time_law)
            f_full += fA_t * q_act_shape

        w_new[i] = (
            2.0 * w[i]
            - (1.0 - beta_local_full[i]) * w_old[i]
            - (EI * dt**2 / mu_local_full[i]) * wxxxx
            + (dt**2 / mu_local_full[i]) * f_full[i]
        ) / (1.0 + beta_local_full[i])

        w_new[0:2] = 0.0
        w_new[-2] = 2.0 * w_new[-3] - w_new[-4]
        w_new[-1] = 2.0 * w_new[-2] - w_new[-3]

        w_old[:] = w
        w[:] = w_new
        bout[n] = w[j_measure]

        if n % preview_stride == 0 or n == nt:
            w_history_preview.append(w.copy())

        if not np.isfinite(bout[n]):
            raise RuntimeError("Simulation instable. Réduire dt ou modifier le maillage.")

    f_res = trouver_frequence_resonance(bout, tt)
    temps_calcul = float(tt[-1])

    infos = {
        "I": I,
        "EI": EI,
        "mu": mu,
        "dx": dx,
        "dt": dt,
        "f_res": f_res,
        "temps_simule": T_sim,
        "temps_calcul_mesure": temps_calcul,
    }

    return {
        "x": x,
        "tt": tt,
        "w_final": w.copy(),
        "bout": bout,
        "mu_local": mu_local_full,
        "w_history_preview": w_history_preview,
        "infos": infos,
    }


# ==========================================================
# INTERFACE TKINTER + MATPLOTLIB
# ==========================================================

class SimulateurApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Simulateur de poutre encastrée")
        self.geometry("1600x1000")  # fenêtre plus grande pour plus de hauteur
        self.minsize(1200, 760)
        self.stop_flag = False

        self.vars = {}
        self.last_results = None

        self._build_styles()
        self._build_layout()
        self._build_form()
        self._build_plots()
        self._build_status_panel()

    def _build_styles(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        self.configure(bg="#121212")
        style.configure(".", background="#121212", foreground="#e8e8e8", fieldbackground="#1e1e1e")
        style.configure("TFrame", background="#121212")
        style.configure("TLabel", background="#121212", foreground="#e8e8e8")
        style.configure("Title.TLabel", font=("Segoe UI", 18, "bold"), background="#121212", foreground="#4cc9f0")
        style.configure("Section.TLabelframe", background="#121212", foreground="#ffffff")
        style.configure("Section.TLabelframe.Label", font=("Segoe UI", 10, "bold"), background="#121212", foreground="#ffffff")
        style.configure("TEntry", fieldbackground="#1e1e1e", foreground="#ffffff")
        style.map("TEntry", fieldbackground=[("active", "#252525")])
        style.configure("TCheckbutton", background="#121212", foreground="#e8e8e8")
        style.configure("TRadiobutton", background="#121212", foreground="#e8e8e8")
        style.configure("TButton", background="#2a2a2a", foreground="#2ecc71")
        style.map("TButton", background=[("active", "#3a3a3a")])
        style.configure("TCombobox",
        fieldbackground="#2ecc71",   # fond
        foreground="#000000",        # texte
        background="#2ecc71"
)
        style.configure("TNotebook", background="#121212", borderwidth=0)
        style.configure("TNotebook.Tab", background="#1f1f1f", foreground="#dcdcdc", padding=(14, 8))
        style.map("TNotebook.Tab", background=[("selected", "#2f2f2f")], foreground=[("selected", "#ffffff")])
        style.configure("Status.TLabel", font=("Segoe UI", 10), background="#121212", foreground="#e8e8e8")

    def stop_simulation(self):
        self.stop_flag = True

    def _build_layout(self):
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self.left = ttk.Frame(self, padding=10)
        self.left.grid(row=0, column=0, sticky="nsw")

        self.right = ttk.Frame(self, padding=10)
        self.right.grid(row=0, column=1, sticky="nsew")
        self.right.rowconfigure(1, weight=1)
        self.right.columnconfigure(0, weight=1)

        title = ttk.Label(
            self.right,
            text="Simulateur physique de la lame encastrée",
            style="Title.TLabel",
            wraplength=800,
            justify="center",
        )
        title.grid(row=0, column=0, sticky="ew", pady=(0, 10))

    def _add_entry(self, parent, row, label, key, default):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=3)
        var = tk.StringVar(value=str(default))
        ttk.Entry(parent, textvariable=var, width=14).grid(row=row, column=1, sticky="ew", padx=4, pady=3)
        self.vars[key] = var

    def _add_check(self, parent, row, label, key, default):
        var = tk.BooleanVar(value=default)
        ttk.Checkbutton(parent, text=label, variable=var).grid(row=row, column=0, columnspan=2, sticky="w", padx=4, pady=3)
        self.vars[key] = var

    def _build_form(self):
        canvas = tk.Canvas(self.left, bg="#E9CCCC", highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.left, orient="vertical", command=canvas.yview)
        scroll_frame = ttk.Frame(canvas)

        scroll_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set, width=300, height=1500)  # largeur + hauteur augmentées

        canvas.grid(row=0, column=0, sticky="ns")
        scrollbar.grid(row=0, column=1, sticky="ns")

        # Lame
        lf_beam = ttk.LabelFrame(scroll_frame, text="1. Paramètres de la lame", padding=8, style="Section.TLabelframe")
        lf_beam.grid(row=0, column=0, sticky="ew", pady=6)
        lf_beam.columnconfigure(1, weight=1)
        self._add_entry(lf_beam, 0, "Largeur b [m]", "beam_b", 0.07)
        self._add_entry(lf_beam, 1, "Épaisseur h [m]", "beam_h", 0.002)
        self._add_entry(lf_beam, 2, "Longueur L [m]", "beam_L", 0.246)
        self._add_entry(lf_beam, 3, "Module E [Pa]", "beam_E", 17.6e9)
        self._add_entry(lf_beam, 4, "Masse volumique ρ [kg/m³]", "beam_rho", 1800)
        self._add_entry(lf_beam, 5, "Tau [s]", "damp_tau", 0.7)

        # Plateau / charge / aimant
        lf_masses = ttk.LabelFrame(scroll_frame, text="2. Masses et positions", padding=8, style="Section.TLabelframe")
        lf_masses.grid(row=1, column=0, sticky="ew", pady=6)
        lf_masses.columnconfigure(1, weight=1)
        self._add_check(lf_masses, 0, "Activer plateau", "plateau_active", True)
        self._add_entry(lf_masses, 1, "Masse plateau [kg]", "plateau_m", 0.075)
        self._add_entry(lf_masses, 2, "Centre plateau [m]", "plateau_xc", 0.1336)
        self._add_entry(lf_masses, 3, "Longueur plateau [m]", "plateau_L", 0.060)

        self._add_check(lf_masses, 4, "Activer charge mesurée", "load_active", True)
        self._add_entry(lf_masses, 5, "Masse charge [kg]", "load_m", 0.05)
        self._add_entry(lf_masses, 6, "Position charge [m]", "load_x", 0.136)

        self._add_check(lf_masses, 7, "Activer aimant", "magnet_active", True)
        self._add_entry(lf_masses, 8, "Masse aimant [kg]", "magnet_m", 0.01)
        self._add_entry(lf_masses, 9, "Position aimant [m]", "magnet_x", 0.24)

        # Actionneur
        lf_act = ttk.LabelFrame(scroll_frame, text="3. Actionneur et commande", padding=8, style="Section.TLabelframe")
        lf_act.grid(row=2, column=0, sticky="ew", pady=6)
        lf_act.columnconfigure(1, weight=1)
        self._add_check(lf_act, 0, "Activer actionneur", "act_active", False)
        self._add_entry(lf_act, 1, "Position actionneur [m]", "act_xc", 0.14)
        self._add_entry(lf_act, 2, "Longueur actionneur [m]", "act_L", 0.060)

        ttk.Label(lf_act, text="Mode").grid(row=3, column=0, sticky="w", padx=4, pady=3)
        self.vars["act_mode"] = tk.StringVar(value="constant")
        mode_box = ttk.Combobox(lf_act, textvariable=self.vars["act_mode"], state="readonly", width=12)
        mode_box["values"] = ("constant", "pulse", "sin")
        mode_box.grid(row=3, column=1, sticky="ew", padx=4, pady=3)

        self._add_entry(lf_act, 4, "Amplitude f0 [N/m]", "act_f0", 0.0)
        self._add_entry(lf_act, 5, "t_on [s]", "act_t_on", 0.0)
        self._add_entry(lf_act, 6, "t_off [s]", "act_t_off", 0.02)
        self._add_entry(lf_act, 7, "Fréquence [Hz]", "act_freq", 10.0)
        self._add_entry(lf_act, 8, "Phase [rad]", "act_phase", 0.0)

        # Capteur / position de mesure
        lf_measure = ttk.LabelFrame(scroll_frame, text="4.  Mesure / prototype", padding=8, style="Section.TLabelframe")
        lf_measure.grid(row=3, column=0, sticky="ew", pady=6)
        lf_measure.columnconfigure(1, weight=1)
        self._add_entry(lf_measure, 0, "Position mesurée [m]", "measure_x", 0.246)
    
        ttk.Label(lf_measure, text="CSV prototype").grid(row=3, column=0, sticky="w", padx=4, pady=3)
        self.vars["prototype_csv"] = tk.StringVar(value="")
        ttk.Entry(lf_measure, textvariable=self.vars["prototype_csv"], width=14).grid(row=3, column=1, sticky="ew", padx=4, pady=3)
        ttk.Button(lf_measure, text="Choisir fichier", command=self.load_prototype_csv).grid(row=4, column=0, columnspan=2, sticky="ew", padx=4, pady=4)

        # Numérique
        lf_num = ttk.LabelFrame(scroll_frame, text="5. Numérique et exécution", padding=8, style="Section.TLabelframe")
        lf_num.grid(row=4, column=0, sticky="ew", pady=6)
        lf_num.columnconfigure(1, weight=1)
        self._add_entry(lf_num, 0, "nx0", "num_nx0", 30)
        self._add_entry(lf_num, 1, "dt [s]", "num_dt", 1e-5)
        self._add_entry(lf_num, 2, "Durée simulation [s]", "num_T", 8.0)
        self._add_check(lf_num, 3, "Animation demandée", "display_animate", False)

        # Boutons
        btn_frame = ttk.LabelFrame(scroll_frame, text="6. Actions", padding=8, style="Section.TLabelframe")
        btn_frame.grid(row=5, column=0, sticky="ew", pady=6)
        ttk.Button(btn_frame, text="Lancer la simulation", command=self.run_simulation).grid(row=0, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(btn_frame, text="Exporter réponse CSV", command=self.export_csv).grid(row=1, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(btn_frame, text="Sauver configuration JSON", command=self.save_config).grid(row=2, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(btn_frame, text="Charger configuration JSON", command=self.load_config).grid(row=3, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(btn_frame, text="Guide utilisateur", command=self.show_help).grid(row=4, column=0, sticky="ew", padx=4, pady=4)
        ttk.Button(btn_frame, text="STOP", command=self.stop_simulation).grid(row=5, column=0, sticky="ew", padx=4, pady=4)

    def _build_plots(self):
        self.notebook = ttk.Notebook(self.right)
        self.notebook.grid(row=1, column=0, sticky="nsew")

        self.tab_realtime = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_realtime, text="Réponse temps réel")
        self.tab_realtime.columnconfigure(0, weight=1)
        self.tab_realtime.columnconfigure(1, weight=1)
        self.tab_realtime.rowconfigure(0, weight=1)

        self.fig_rt = Figure(figsize=(10, 5), dpi=100)
        self.fig_rt.subplots_adjust(hspace=0.4)
        self.ax_rt_signal = self.fig_rt.add_subplot(211)  # haut
        self.ax_rt_beam = self.fig_rt.add_subplot(212)    # bas
        self.fig_rt.patch.set_facecolor("#121212")
        for ax in [self.ax_rt_signal, self.ax_rt_beam]:
            ax.set_facecolor("#1a1a1a")
            ax.tick_params(colors="white")
            ax.xaxis.label.set_color("white")
            ax.yaxis.label.set_color("white")
            ax.title.set_color("white")
            for spine in ax.spines.values():
                spine.set_color("#888888")
        self.ax_rt_signal.set_title("Déflexion au point de mesure")
        self.ax_rt_beam.set_title("Animation de la lame")
        self.canvas_rt = FigureCanvasTkAgg(self.fig_rt, master=self.tab_realtime)
        self.canvas_rt.get_tk_widget().grid(row=0, column=0, columnspan=2, sticky="nsew")

        self.tab_proto = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_proto, text="Signal vs prototype")
        self.tab_proto.columnconfigure(0, weight=1)
        self.tab_proto.rowconfigure(1, weight=1)

        info_frame = ttk.Frame(self.tab_proto)
        info_frame.grid(row=0, column=0, sticky="ew", padx=6, pady=6)
        ttk.Label(info_frame, text="Fichier prototype chargé :").grid(row=0, column=0, sticky="w")
        self.prototype_file_var = tk.StringVar(value="Aucun fichier")
        ttk.Label(info_frame, textvariable=self.prototype_file_var).grid(row=0, column=1, sticky="w", padx=8)

        self.fig_proto = Figure(figsize=(10, 5), dpi=100)
        self.ax_proto = self.fig_proto.add_subplot(111)
        self.fig_proto.patch.set_facecolor("#121212")
        self.ax_proto.set_facecolor("#1a1a1a")
        self.ax_proto.tick_params(colors="white")
        self.ax_proto.xaxis.label.set_color("white")
        self.ax_proto.yaxis.label.set_color("white")
        self.ax_proto.title.set_color("white")
        for spine in self.ax_proto.spines.values():
            spine.set_color("#888888")
        self.canvas_proto = FigureCanvasTkAgg(self.fig_proto, master=self.tab_proto)
        self.canvas_proto.get_tk_widget().grid(row=1, column=0, sticky="nsew")

        self.tab_mass = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_mass, text="Répartition de masse")
        self.tab_mass.columnconfigure(0, weight=1)
        self.tab_mass.rowconfigure(0, weight=1)

        self.fig_mass = Figure(figsize=(10, 5), dpi=100)
        self.ax_mass = self.fig_mass.add_subplot(111)
        self.fig_mass.patch.set_facecolor("#121212")
        self.ax_mass.set_facecolor("#1a1a1a")
        self.ax_mass.tick_params(colors="white")
        self.ax_mass.xaxis.label.set_color("white")
        self.ax_mass.yaxis.label.set_color("white")
        self.ax_mass.title.set_color("white")
        for spine in self.ax_mass.spines.values():
            spine.set_color("#888888")
        self.canvas_mass = FigureCanvasTkAgg(self.fig_mass, master=self.tab_mass)
        self.canvas_mass.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        self.prototype_data = None

    def _build_status_panel(self):
        status = ttk.LabelFrame(
            self.right,
            text="Fréquence de la lame",
            padding=8,
            style="Section.TLabelframe"
        )
        status.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        status.columnconfigure(1, weight=1)

        self.status_vars = {
            "frequence": tk.StringVar(value="--- Hz"),
        }

        ttk.Label(status, text="Fréquence :", style="Status.TLabel").grid(
            row=0, column=0, sticky="w", padx=4, pady=2
        )
        ttk.Label(status, textvariable=self.status_vars["frequence"], style="Status.TLabel").grid(
            row=0, column=1, sticky="w", padx=4, pady=2
        )

    def _float(self, key):
        return float(self.vars[key].get())

    def _int(self, key):
        return int(float(self.vars[key].get()))

    def _bool(self, key):
        return bool(self.vars[key].get())

    def collect_params(self):
        return SimParams(
            beam=BeamParams(
                b=self._float("beam_b"),
                h=self._float("beam_h"),
                L=self._float("beam_L"),
                E=self._float("beam_E"),
                rho=self._float("beam_rho"),
            ),
            num=NumParams(
                nx0=self._int("num_nx0"),
                dt=self._float("num_dt"),
                T_sim=self._float("num_T"),
            ),
            physics=PhysicsParams(),
            damping=DampingParams(tau=self._float("damp_tau")),
            plateau=PlateauParams(
                active=self._bool("plateau_active"),
                m=self._float("plateau_m"),
                x_center=self._float("plateau_xc"),
                length=self._float("plateau_L"),
            ),
            load=LoadParams(
                active=self._bool("load_active"),
                m=self._float("load_m"),
                x=self._float("load_x"),
            ),
            magnet=MagnetParams(
                active=self._bool("magnet_active"),
                m=self._float("magnet_m"),
                x=self._float("magnet_x"),
            ),
            actuator=ActuatorParams(
                active=self._bool("act_active"),
                x_center=self._float("act_xc"),
                length=self._float("act_L"),
                time_law=ActuatorTimeLaw(
                    mode=self.vars["act_mode"].get(),
                    f0=self._float("act_f0"),
                    t_on=self._float("act_t_on"),
                    t_off=self._float("act_t_off"),
                    freq=self._float("act_freq"),
                    phase=self._float("act_phase"),
                ),
            ),
            display=DisplayParams(animate=self._bool("display_animate"), plot_every=20),
        )

    def run_simulation(self):
        self.stop_flag = False
        try:
            params = self.collect_params()
            measure_x = self._float("measure_x")
            L = params.beam.L
            if not (0.0 <= measure_x <= L):
                messagebox.showerror("Erreur de saisie", f"La position mesurée doit être entre 0 et {L:.3f} m.")
                return
        except Exception as e:
            messagebox.showerror("Erreur de saisie", f"Paramètres invalides :\n{e}")
            return

        try:
            t0 = time.perf_counter()
            results = simuler_lame(params, measure_x)
            elapsed = time.perf_counter() - t0
            self.last_results = results
            self.update_plots(results)
            self.update_status(results, elapsed)
        except Exception as e:
            messagebox.showerror("Erreur simulation", str(e))

    def update_plots(self, results):
        x = results["x"]
        tt = results["tt"]
        bout = results["bout"]
        mu_local = results["mu_local"]
        w_history = results.get("w_history_preview", None)

        self.ax_mass.clear()
        self.ax_mass.set_facecolor("#1a1a1a")
        self.ax_mass.plot(x, mu_local)
        self.ax_mass.set_title("Profil de masse linéique locale", color="white")
        self.ax_mass.set_xlabel("x [m]")
        self.ax_mass.set_ylabel("μ locale [kg/m]")
        self.ax_mass.grid(True, color="#333333")
        self.ax_mass.tick_params(colors="white")
        for spine in self.ax_mass.spines.values():
            spine.set_color("#888888")
        self.canvas_mass.draw_idle()

        self.ax_proto.clear()
        self.ax_proto.set_facecolor("#1a1a1a")
        self.ax_proto.plot(tt, bout, label="Simulation")
        if self.prototype_data is not None:
            tp, yp = self.prototype_data
            self.ax_proto.plot(tp, yp, "--", label="Prototype")
        self.ax_proto.set_title("Signal simulé vs prototype", color="white")
        self.ax_proto.set_xlabel("Temps [s]")
        self.ax_proto.set_ylabel("Déflexion [m]")
        self.ax_proto.grid(True, color="#333333")
        self.ax_proto.tick_params(colors="white")
        for spine in self.ax_proto.spines.values():
            spine.set_color("#888888")
        self.ax_proto.legend()
        self.canvas_proto.draw_idle()

        self.animate_realtime(tt, bout, x, w_history)

    def update_status(self, results, elapsed):
        f_res = results["infos"]["f_res"]
        self.status_vars["frequence"].set(f"{f_res:.3f} Hz")

    def load_prototype_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if not path:
            return
        self.vars["prototype_csv"].set(path)
        self.prototype_file_var.set(os.path.basename(path))
        try:
            data = np.loadtxt(path, delimiter=",", skiprows=1)
            if data.ndim == 1:
                data = data.reshape(-1, 2)
            self.prototype_data = (data[:, 0], data[:, 1])
            if self.last_results is not None:
                self.update_plots(self.last_results)
        except Exception as e:
            messagebox.showerror("Erreur CSV", f"Impossible de lire le fichier prototype :{e}")

    def animate_realtime(self, tt, bout, x, w_history):
        npts = len(tt)
        step = max(1, npts // 50)
        indices = list(range(0, npts, step))
        if indices[-1] != npts - 1:
            indices.append(npts - 1)

        for k in indices:
            if self.stop_flag:
                print("Simulation arrêtée par l'utilisateur")
                break
            self.ax_rt_signal.clear()
            self.ax_rt_beam.clear()
            for ax in [self.ax_rt_signal, self.ax_rt_beam]:
                ax.set_facecolor("#1a1a1a")
                ax.tick_params(colors="white")
                ax.xaxis.label.set_color("white")
                ax.yaxis.label.set_color("white")
                ax.title.set_color("white")
                for spine in ax.spines.values():
                    spine.set_color("#888888")
                ax.grid(True, color="#333333")

            self.ax_rt_signal.plot(tt[:k+1], bout[:k+1])

            # limites fixes
            self.ax_rt_signal.set_xlim(0, tt[-1])
            self.ax_rt_signal.set_ylim(np.min(bout), np.max(bout))
            self.ax_rt_signal.set_title("Déflexion au point de mesure en temps réel", color="white")
            self.ax_rt_signal.set_xlabel("Temps [s]")
            self.ax_rt_signal.set_ylabel("Déflexion [m]")

            if w_history is not None and len(w_history) > 0:
                idx_hist = min(len(w_history) - 1, int(k / max(1, npts / len(w_history))))
                self.ax_rt_beam.plot(x, 1000.0 * w_history[idx_hist])
                self.ax_rt_beam.set_xlim(0, np.max(x))
                self.ax_rt_beam.set_ylim(-8, 4)  # à ajuster selon ton système
            else:
                self.ax_rt_beam.plot(x, np.zeros_like(x))
            self.ax_rt_beam.set_title("Simulation de la lame en temps réel", color="white")
            self.ax_rt_beam.set_xlabel("x [m]")
            self.ax_rt_beam.set_ylabel("Déflexion [mm]")

            self.canvas_rt.draw_idle()
            self.update_idletasks()
            self.update()
            #time.sleep(0.001)

    def export_csv(self):
        if self.last_results is None:
            messagebox.showwarning("Aucun résultat", "Lance d'abord une simulation.")
            return

        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["t_s", "deformation_bout_m"])
            for t, y in zip(self.last_results["tt"], self.last_results["bout"]):
                writer.writerow([t, y])

        messagebox.showinfo("Export terminé", "Réponse exportée en CSV.")

    def save_config(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
        if not path:
            return

        params = self.collect_params()
        data = asdict(params)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        messagebox.showinfo("Sauvegarde", "Configuration enregistrée.")

    def load_config(self):
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if not path:
            return

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        mapping = {
            "beam_b": data["beam"]["b"],
            "beam_h": data["beam"]["h"],
            "beam_L": data["beam"]["L"],
            "beam_E": data["beam"]["E"],
            "beam_rho": data["beam"]["rho"],
            "damp_tau": data["damping"]["tau"],
            "plateau_active": data["plateau"]["active"],
            "plateau_m": data["plateau"]["m"],
            "plateau_xc": data["plateau"]["x_center"],
            "plateau_L": data["plateau"]["length"],
            "load_active": data["load"]["active"],
            "load_m": data["load"]["m"],
            "load_x": data["load"]["x"],
            "magnet_active": data["magnet"]["active"],
            "magnet_m": data["magnet"]["m"],
            "magnet_x": data["magnet"]["x"],
            "act_active": data["actuator"]["active"],
            "act_xc": data["actuator"]["x_center"],
            "act_L": data["actuator"]["length"],
            "act_mode": data["actuator"]["time_law"]["mode"],
            "act_f0": data["actuator"]["time_law"]["f0"],
            "act_t_on": data["actuator"]["time_law"]["t_on"],
            "act_t_off": data["actuator"]["time_law"]["t_off"],
            "act_freq": data["actuator"]["time_law"]["freq"],
            "act_phase": data["actuator"]["time_law"]["phase"],
            "num_nx0": data["num"]["nx0"],
            "num_dt": data["num"]["dt"],
            "num_T": data["num"]["T_sim"],
            "display_animate": data["display"]["animate"],
        }

        for key, value in mapping.items():
            self.vars[key].set(value)

        messagebox.showinfo("Chargement", "Configuration chargée.")

    def show_help(self):
        messagebox.showinfo(
        "Guide utilisateur",
        "GUIDE UTILISATEUR DU SIMULATEUR DE LAME\n\n"

        "1. PARAMÈTRES DE LA LAME\n"
        "- Largeur b [m] : largeur de la lame.\n"
        "- Épaisseur h [m] : épaisseur de la lame.\n"
        "- Longueur L [m] : longueur encastrée-libre de la lame.\n"
        "- Module E [Pa] : module de Young du matériau.\n"
        "- Masse volumique rho [kg/m³] : densité du matériau.\n"
        "- Tau [s] : constante de temps utilisée pour l’amortissement visqueux.\n\n"

        "2. MASSES ET POSITIONS\n"
        "- Plateau : masse répartie sur un segment de la lame.\n"
        "- Masse plateau [kg] : masse totale du plateau.\n"
        "- Centre plateau [m] : position du centre du plateau sur la lame.\n"
        "- Longueur plateau [m] : longueur du segment occupé par le plateau.\n"
        "- Charge mesurée : masse ponctuelle représentant la charge à peser.\n"
        "- Masse charge [kg] : masse de l’objet posé sur la lame.\n"
        "- Position charge [m] : position de cette charge sur la lame.\n"
        "- Aimant : masse ponctuelle de l’aimant fixé sur la lame.\n"
        "- Masse aimant [kg] : masse de l’aimant.\n"
        "- Position aimant [m] : position de l’aimant sur la lame.\n\n"

        "3. ACTIONNEUR ET COMMANDE\n"
        "- Activer actionneur : active ou désactive l’effort réparti de l’actionneur.\n"
        "- Position actionneur [m] : centre de la zone d’action de l’actionneur.\n"
        "- Longueur actionneur [m] : longueur du segment sur lequel l’actionneur agit.\n"
        "- Mode : loi temporelle de l’effort appliqué.\n"
        "    * constant : effort constant dans le temps.\n"
        "    * pulse : effort appliqué seulement entre t_on et t_off.\n"
        "    * sin : effort sinusoïdal.\n"
        "- Amplitude f0 [N/m] : intensité linéique de la force de l’actionneur.\n"
        "- t_on [s] et t_off [s] : début et fin d’un pulse.\n"
        "- Fréquence [Hz] : fréquence du sinus si mode sin.\n"
        "- Phase [rad] : phase initiale du sinus.\n\n"

        "4. MESURE / PROTOTYPE\n"
        "- Position mesurée [m] : position x sur la lame où le signal simulé est extrait.\n"
        "  Si cette position vaut L, on mesure au bout de la lame.\n"
        "  Si elle correspond à la position réelle du capteur, la comparaison avec le prototype est plus cohérente.\n"
        "- CSV prototype : fichier de mesure expérimentale à comparer avec la simulation.\n"
        "- Choisir fichier : permet de charger le signal expérimental dans l’onglet 'Signal vs prototype'.\n\n"

        "5. PARAMÈTRES NUMÉRIQUES\n"
        "- nx0 : nombre de points physiques de discrétisation spatiale.\n"
        "  Plus nx0 est grand, plus la simulation est précise, mais plus elle est lente.\n"
        "- dt [s] : pas de temps numérique.\n"
        "  Un dt trop grand peut rendre la simulation instable.\n"
        "- Durée simulation [s] : temps physique total simulé.\n"
        "- Animation demandée : permet d’activer l’animation de la lame pendant l’affichage.\n\n"

        "6. BOUTONS D’ACTION\n"
        "- Lancer la simulation : exécute le calcul avec les paramètres entrés.\n"
        "- Exporter réponse CSV : exporte le signal simulé au point mesuré.\n"
        "- Sauver configuration JSON : enregistre les paramètres actuels.\n"
        "- Charger configuration JSON : recharge une configuration sauvegardée.\n"
        "- STOP : interrompt l’animation en cours.\n\n"

        "7. ONGLETS D’AFFICHAGE\n"
        "- Réponse temps réel :\n"
        "  * graphique du haut : signal simulé au point de mesure en fonction du temps.\n"
        "  * graphique du bas : animation de la déformation de la lame.\n"
        "- Signal vs prototype : compare le signal simulé et le signal expérimental chargé.\n"
        "- Répartition de masse : montre la masse linéique locale effective le long de la lame.\n\n"

        "8. FRÉQUENCE DE LA LAME\n"
        "- La fréquence affichée correspond à la fréquence dominante extraite du signal simulé.\n"
        "- Elle est estimée par FFT sur le signal au point mesuré.\n"
        "- Pour une mesure représentative, choisir une position où le mode de vibration est bien visible.\n\n"

        "9. CONSEILS D’UTILISATION\n"
        "- Vérifier que toutes les positions sont comprises entre 0 et L.\n"
        "- Commencer avec une durée de simulation courte pour tester rapidement.\n"
        "- Si la simulation devient lente, réduire nx0 ou la durée simulée.\n"
        "- Si la courbe semble instable, réduire dt.\n"
        "- Pour comparer au prototype, utiliser la même position de mesure que le capteur réel.\n"
    )


if __name__ == "__main__":
    app = SimulateurApp()
    app.mainloop()
