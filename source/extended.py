import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass



# =================================================================================
#                                   Helpers
# =================================================================================


# ========= Model Functions =========
def sigmoid(V, Q_max, theta, sigma):
    """
    Sigmoidal neuronal firing-rate function Q(V).
    """
    return Q_max / (1 + np.exp(-(V - theta) / sigma))


def unit_step(x):
    """
    Heaviside unit-step function U(x).
    """
    return 1.0 if x >= 0 else 0.0


def circadian_drive(X, Y, c1, c2, c3):
    """
    Circadian drive C(X, Y) for the extended model.
    """
    C = (
        0.1 * (X + 1) / 2
        + ((c1 * X - c2 * Y + c3) / (X + 2))**2
    )

    return C


@dataclass
class LightSquare:
    """
    Periodic daylight intensity as a square function.

    Parameters
    ----------
    t : float
        Time in seconds, t=0 at midnight.
    I_ext : float
        The intensity of the main light signal in lux. Maximal intensity.
    I_night : float
        Ambient light intensity
    sunrise, sunset : float
        Clock hours.

    """
    I_ext: float = 200
    I_am: float = 0
    sunrise: float = 8
    sunset: float = 20

    def __call__(self, t):
        hour = (t / 3600) % 24

        if self.sunrise <= hour < self.sunset:
            return self.I_ext + self.I_am

        return self.I_am


# ========= Parameters =========
@dataclass
class Parameters_Ext:
    """
    Parameters for the extended AAS sleep-wake model.

    Time is expressed in seconds.

            Neural parameters
        -----------------
        v_vm
            Weight from MA to VLPO.
        v_mv
            Weight from VLPO to MA.
        v_vH
            Weight of homeostatic drive on VLPO.
        v_vC
            Weight of circadian drive on VLPO.
        mu
            Weight of MA firing on homeostatic drive.

        A_v
            Constant input to VLPO.
        A_m
            Constant input to MA.

        tau_v
            VLPO time constant.
        tau_m
            MA time constant.
        tau_h
            Homeostatic time constant.

        Sigmoid parameters
        ------------------
        Q_max
            Maximum firing rate.
        theta
            Mean firing threshold.
        sigma
            Sigmoid slope parameter.

        Circadian oscillator parameters
        -------------------------------
        tau_x
        tau_y
        tau_c
        gamma
        delta

        c1
        c2
        c3

        v_Xn
        r
        V_th
            Threshold for sleep

        Photic input parameters
        -----------------------
        v_Xp
        v_YY
        v_YX
        epsilon

        tau_P
        beta
        alpha_0
        I_0
        I_1
    """

    # ------------------------------------------------------------
    # Neuronal firing-rate parameters
    # ------------------------------------------------------------
    Q_max: float = 100.0       # Hz
    theta: float = 10.0        # mV
    sigma: float = 3.0         # mV

    # ------------------------------------------------------------
    # Neural time constants
    # ------------------------------------------------------------
    tau_v: float = 50.0        # s
    tau_m: float = 50.0        # s

    # ------------------------------------------------------------
    # Neural coupling parameters
    # ------------------------------------------------------------
    v_vm: float = -2.1         # mV s
    v_mv: float = -1.8         # mV s

    v_vH: float = 1.0          # mV
    v_vC: float = -0.5         # mV

    # ------------------------------------------------------------
    # Constant neuronal inputs
    # ------------------------------------------------------------
    A_v: float = -10.3         # mV
    A_m: float = 1.3           # mV

    # ------------------------------------------------------------
    # Sleep/wake threshold
    # ------------------------------------------------------------
    V_th: float = -2.0         # mV

    # ------------------------------------------------------------
    # Homeostatic drive
    # ------------------------------------------------------------
    tau_h: float = 58.0 * 3600          # s
    mu: float = 4.57                  # s

    # ------------------------------------------------------------
    # Circadian oscillator
    # ------------------------------------------------------------
    tau_x: float = (24.0 / (2 * np.pi)) * 3600   # s
    tau_y: float = (24.0 / (2 * np.pi)) * 3600   # s

    tau_c: float = 24.2 * 3600                    # s
    delta: float = (24.2 / 0.99729) * 3600        # s

    gamma: float = 0.13

    # Circadian drive C(X,Y)
    c1: float = 0.838
    c2: float = 0.676
    c3: float = 1.136

    # ------------------------------------------------------------
    # Non-photic input
    # ------------------------------------------------------------
    v_Xn: float = 0.032
    r: float = 10.0

    # ------------------------------------------------------------
    # Photic input
    # ------------------------------------------------------------
    v_Xp: float = 37.0*40

    v_YY: float = (12.33 / 60.0) * 3600   # s
    v_YX: float = (20.35 / 60.0) * 3600   # s

    epsilon: float = 0.4

    # ------------------------------------------------------------
    # Light adaptation
    # ------------------------------------------------------------
    beta: float = 0.007 / 60.0       # s^-1 
    alpha_0: float = 0.1 / 60.0      # s^-1

    I_0: float = 9500.0              # lx
    I_1: float = 100.0               # lx

    tau_P: float = 1.0               # s


# ========= Initial Conditions =========
def initials_ext():
    """
    Initial conditions for extended model corresponding to midnight. Varies depending on the expected input, but these serve as a reasonable first estimate.

    These initial conditions are found by letting I_ext = 100 lx and letting the dynamics settle.
    """

    initials = [2.09,  # VV
                -10.731,   # Vm
                12.906,  # H
                -0.972,  # X
                -0.718,   # Y
                0.079]   # P
    return initials



# =================================================================================
#                              Model Implementation
# =================================================================================


def Extended(
    t,
    state,
    model_parameters,
    light_intensity,
    forced_wake = False
):
    """
    Extended model of Ascending Arousal System coupled to a circadian oscillator.

    Parameters
    ----------
    t : float
        Time in seconds.

    state : array-like
        State variables:

        - Vv : mean cell-body potential of the VLPO
        - Vm : mean cell-body potential of the MA group
        - H  : homeostatic sleep drive
        - X  : circadian oscillator state
        - Y  : circadian oscillator state
        - P  : photic adaptation state

    model_parameters : dataclass
        Model parameters.

    light_intensity : LightSquare
        Light intensity dataclass.

    forced_wake : bool
        If True, neuronal potentials Vv and Vm are held constant,
        following the same forced-wake approach as the original AAS
        implementation.

    Returns
    -------
    tuple
        Time derivatives:

        (dVv_dt, dVm_dt, dH_dt, dX_dt, dY_dt, dP_dt)
    """

    # ------------------------------------------------------------
    # State variables
    # ------------------------------------------------------------

    Vv, Vm, H, X, Y, P = state


    # ------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------

    # Neural coupling
    v_vm = model_parameters.v_vm
    v_mv = model_parameters.v_mv
    v_vH = model_parameters.v_vH
    v_vC = model_parameters.v_vC
    mu = model_parameters.mu

    # Constant neuronal inputs
    A_v = model_parameters.A_v
    A_m = model_parameters.A_m

    # Neural / homeostatic time constants
    tau_v = model_parameters.tau_v
    tau_m = model_parameters.tau_m
    tau_h = model_parameters.tau_h

    # Firing-rate function
    Q_max = model_parameters.Q_max
    theta = model_parameters.theta
    sigma = model_parameters.sigma

    # Circadian oscillator
    tau_x = model_parameters.tau_x
    tau_y = model_parameters.tau_y
    tau_c = model_parameters.tau_c

    gamma = model_parameters.gamma
    delta = model_parameters.delta

    c1 = model_parameters.c1
    c2 = model_parameters.c2
    c3 = model_parameters.c3

    # Non-photic input
    v_Xn = model_parameters.v_Xn
    r = model_parameters.r
    V_th = model_parameters.V_th

    # Photic input
    v_Xp = model_parameters.v_Xp
    v_YY = model_parameters.v_YY
    v_YX = model_parameters.v_YX
    epsilon = model_parameters.epsilon

    # Photic adaptation
    tau_P = model_parameters.tau_P
    beta = model_parameters.beta
    alpha_0 = model_parameters.alpha_0
    I_0 = model_parameters.I_0
    I_1 = model_parameters.I_1


    # ------------------------------------------------------------
    # Neuronal firing rates
    # ------------------------------------------------------------

    Q_v = sigmoid(
        Vv,
        Q_max=Q_max,
        theta=theta,
        sigma=sigma
    )

    Q_m = sigmoid(
        Vm,
        Q_max=Q_max,
        theta=theta,
        sigma=sigma
    )


    # ------------------------------------------------------------
    # Sleep / wake state
    # Equation (9)
    # ------------------------------------------------------------

    S = unit_step(Vm - V_th)


    # ------------------------------------------------------------
    # Light intensity I(t)
    # ------------------------------------------------------------

    if callable(light_intensity):
        I = light_intensity(t)
    else:
        I = light_intensity

    if I < 0:
        raise ValueError("Light intensity I(t) cannot be negative.")


    # ------------------------------------------------------------
    # Photic sensitivity
    # Equation (13)
    # ------------------------------------------------------------

    alpha_I = (
        alpha_0
        * S
        * I / (I + I_1)
        * np.sqrt(I / I_0)
    )


    # ------------------------------------------------------------
    # Photic inputs
    # Equations (10) and (11)
    # ------------------------------------------------------------

    C_Xp = (
        v_Xp
        * alpha_I
        * (1 - P)
        * (1 - epsilon * X)
        * (1 - epsilon * Y)
    )

    C_Yp = (
        alpha_I
        * (1 - P)
        * (1 - epsilon * X)
        * (1 - epsilon * Y)
        * (v_YY * Y - v_YX * X)
    )


    # ------------------------------------------------------------
    # Non-photic circadian input
    # Equation (8)
    # ------------------------------------------------------------

    C_Xn = (
        v_Xn
        * (1/3 - (1 - S))
        * (1 - np.tanh(r * X))
    )


    # ------------------------------------------------------------
    # Circadian drive
    # Equation (7)
    # ------------------------------------------------------------

    C = circadian_drive(
        X,
        Y,
        c1=c1,
        c2=c2,
        c3=c3
    )


    # ------------------------------------------------------------
    # Differential equations
    # ------------------------------------------------------------

    # VLPO
    dVv_dt = (
        v_vm * Q_m
        - Vv
        + A_v
        + v_vH * H
        + v_vC * C
    ) / tau_v


    # MA
    dVm_dt = (
        v_mv * Q_v
        - Vm
        + A_m
    ) / tau_m


    # Homeostatic drive
    dH_dt = (
        mu * Q_m
        - H
    ) / tau_h


    # Circadian drive
    dX_dt = (
        Y
        + gamma * (
            (1/3) * X
            + (4/3) * X**3
            - (256/105) * X**7
        )
        + C_Xn
        + C_Xp
    ) / tau_x

    dY_dt = (
        -(delta / tau_c)**2 * X
        + C_Yp
    ) / tau_y


    # Photorecepter activation
    dP_dt = (
        alpha_I * (1 - P)
        - beta * P  
    ) / tau_P


    # ------------------------------------------------------------
    # Forced wake
    # ------------------------------------------------------------

    if forced_wake:
        dVv_dt = 0.0
        dVm_dt = 0.0


    return (
        dVv_dt,
        dVm_dt,
        dH_dt,
        dX_dt,
        dY_dt,
        dP_dt
    )


# =================================================================================
#                                Simulations
# =================================================================================

def simulate_ext(
    t_span, initials, params, light_intensity, forced_wake=False, **solver_options
):
    """"
    Runs a simulation of the extended AAS model using the given parameters and initial conditions.

    Parameters:
    -----------
    t_span : tuple
        - A tuple containing the start and end times of the simulation (in seconds).
    initials : list
        - A list containing the initial conditions for the state variables [Vv, Vm, H].
    params : Parameters
        - An instance of the Parameters dataclass containing the model parameters.
    light_intensity : LightSquare
        - Dataclass of light intensity
    forced_wake : bool, optional
        - If True, the model will enforce wakefulness by setting dVm/dt=dVv/dt=0. False by default.
    **solver_options
        - Additional options to pass to the solver.

    Returns
    -----------------------
    solution: tuple
        - solution.t:
            Time Vector
        - solution.y:
            (Vv, Vm, H, X, Y, P)
        - solution.C:
            Circadian Drive
        - luc:
            Light intensity
        - sleep: 
            1 if sleeping, 0 if awake.

    
    """
    
    options = {"method": "RK45", "max_step": 1}
    options.update(solver_options)

    solution = solve_ivp(
        Extended,
        t_span,
        initials,
        args=(params, light_intensity, forced_wake),
        **options,
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    # Circadian drive
    X = solution.y[3]
    Y = solution.y[4]
    solution.C = circadian_drive(
        X, 
        Y, 
        params.c1, 
        params.c2,
        params.c3)

    # Light Profile
    luc = np.zeros_like(solution.t)
    for i, t in enumerate(solution.t):
        luc[i] = light_intensity(t)

    # Step function representing when sleeping occurs
    Vm = solution.y[1]
    sleep = np.zeros_like(solution.t)
    for i, t in enumerate(solution.t):
        sleep[i] = unit_step(params.V_th - Vm[i])

    return solution.t, solution.y, solution.C, luc, sleep



def simulate_periods(
    initials,
    model_parameters,
    light_intensity,
    transient_hours=1000,
    measurement_hours=1000,
    max_step=60,
    **solver_options
):
    """
    Estimate sleep-wake and circadian periods using
    a fixed transient and measurement window.

    All time variables are in seconds internally.

    Parameters
    ----------
    initials : array_like
        Initial state [Vv, Vm, H, X, Y, P].
    model_parameters : Parameters_Ext
        Parameters of the Extended model.
    light_intensity: LightSquare
        Dataclass of light intensity
    transient_hours : float
        Time of the transient in hours, i.e. the burn-in period before the period is actually calculated.
    measurement_hours : float
        The time in hours over which the period is calculated

    
    Returns
    ---------------------
    tuple
        (Ts, Tc). The period of the sleep-wake cycle Ts and the circadian period Tc.
    """

    t_transient = transient_hours * 3600
    t_final = (transient_hours + measurement_hours) * 3600


    # Differential equations
    def rhs(t, y):
        return Extended(
            t,
            y,
            model_parameters,
            light_intensity=light_intensity
        )

    
    # ------- Events -------
    # These are used to determine the periods Ts and Tc. Events are flagged once a single period is complete. The numerical solver will give a
    # list of the times when this occurs. These events cant therefore be used to calculate the periods.
    
    # Sleep onset: Vm crosses threshold downwards
    def sleep_event(t, y):
        return y[1] - model_parameters.V_th

    sleep_event.direction = -1

    # Circadian marker: X crosses zero upwards
    def circadian_event(t, y):
        return y[3]
    
    circadian_event.direction = 1


    # =========== Simulating ===========
    options = {"method": "RK45", "max_step": max_step, "rtol": 1e-7, "atol": 1e-9}
    options.update(solver_options)

    solution = solve_ivp(
        rhs,
        (0, t_final),
        initials,
        events=[sleep_event, circadian_event],
        **options
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    def mean_period(event_times):
        # Discard events before transient period
        events = event_times[event_times >= t_transient]

        if len(events) < 3:
            return np.nan

        return np.mean(np.diff(events)) / 3600

    Ts = mean_period(solution.t_events[0])
    Tc = mean_period(solution.t_events[1])

    y0 = solution.y[:, -1]
    t0 = solution.t[-1]

    return Ts, Tc






def simulate_forced_wake(
        params, 
        initials, 
        light_intensity, 
        deprivation_day: int, 
        deprivation_time, 
        recovery_time, 
        **solver_options):
    """
    Simulates three phases:
        1. Normal sleep-wake cycle beginning at waking. Goes on for a specified amount of days.
        2. Forced wake for a specified amount of time. Begins at peak circadian drive for the specified day
        3. Return to normal sleep-wake cycle for a specified amount of time.
    It is assumed that the simulation begins at midnight.

    Parameters 
    -----------------
    params: Dataclass or namedtuple
        - Simulation parameters
    initials: list
        - List of initial conditions. Should correspond approximately to waking unless phase 1 is kept long to allow the dynamics
        to settle.
    light_intensity : LightSquare
        - Dataclass of light intensity
    deprivation_day: int
        - On which day to begin sleep deprivation. 0 corresponds to first day.
    deprivation_time: float
        - Amount of sleep deprivation in hours. Represents the total continous time of wake, not time from onset of deprivation (mid day).
    recovery_time: float
        - Amount of recovery in hours

    Returns
    ---------------
    t: np.array
        Time vector in seconds
    y: np.array
        Solution [Vv, Vm, H]
    C: np.array
        Circadian drive
    t_end: float
        Total simulation time. Returned so normal state can be simulated for same amount of time and compared

    
    """
    # Sanity check
    if (
        not isinstance(deprivation_day, (int, np.integer))
        or deprivation_day < 0
    ):
        raise ValueError("deprivation_day must be a nonnegative integer.")

    
    # Boolean value indicating whether a given segments includes forced wake or not 
    FORCED = 1
    NONFORCED = 0

    # Simulation times
    period = 24 * 3600
    t_peak = 12*3600 # Time of peak circadian drive after waking
    t_start = 0 
    t_deprivation = deprivation_day*period + t_peak # Time of beginning of sleep deprivation
    t_recovery = t_deprivation + deprivation_time * 3600 - t_peak # Time of start of recovery
    t_end = t_recovery + recovery_time * 3600  # Time of end of simulation

    # Construct schedule
    segments = [(t_start, t_deprivation, NONFORCED), (t_deprivation, t_recovery, FORCED), (t_recovery, t_end, NONFORCED)]
    
    # Simulation
    state = np.asarray(initials, dtype=float)
    times, states = [], []
    
    options = {"method": "RK45", "max_step": 1}
    options.update(solver_options)

    for start, end, forced in segments:
        sol = solve_ivp(
            Extended,
            (start, end),
            state,
            args=(params, light_intensity, forced),
            **options
        )

        if not sol.success:
            raise RuntimeError(sol.message)

        # Get new initial conditions
        state = sol.y[:, -1].copy()

        # Keep each shared boundary only once.
        keep = slice(None) if not times else slice(1, None)
        times.append(sol.t[keep])
        states.append(sol.y[:, keep])

    t = np.concatenate(times)
    y = np.concatenate(states, axis=1)

    # Circadian drive
    X = y[3]
    Y = y[4]
    C = circadian_drive(
        X, 
        Y, 
        params.c1, 
        params.c2,
        params.c3)
    # Light Profile
    luc = np.zeros_like(t)
    for i, time in enumerate(t):
        luc[i] = light_intensity(time)

    # Step function representing when sleeping occurs
    Vm = y[1]
    sleep = np.zeros_like(t)

    for i, _ in enumerate(t):
        sleep[i] = unit_step(params.V_th - Vm[i])


    return t, y, C, luc, sleep, t_end



def simulate_sleep_grid(
    initials,
    model_parameters,
    light_intensity,
    warmup_days=42,
    plot_days=30,
    dt_minutes=5,
    V_th=-2,
):
    """
    Simulate the extended model and return a 2D sleep-state matrix.

    Rows: days
    Columns: time of day

    True = sleeping, False = awake.


    Parameters
    ------------------------------
    initials: list
        - Initial conditions
    model_parameters: Parameters_Ext
        - Dataclass of parameters
    light_intensity: LightSquare
        - Dataclass of light input
    warmup_days: int
        - Amount of day for dynamics to settle before recording
    plot_days: int
        - Amount of days to records
    dt_minutes: int
        - Sampling period
    V_th: float
        - Threshold for Vm below which the model is considered sleeping

    """

    seconds_per_day = 24 * 3600
    assert 1440 % dt_minutes == 0

    samples_per_day = 1440 // dt_minutes


    rhs = lambda t, y: Extended(
        t, y, model_parameters, light_intensity
    )

    # 1. Warmup
    warmup_end = warmup_days * seconds_per_day

    warmup = solve_ivp(
        rhs,
        (0, warmup_end),
        initials,
        rtol=1e-6,
        atol=1e-8,
        max_step=300
    )

    if not warmup.success:
        raise RuntimeError(warmup.message)

    # 2. Record the next plot_days days
    t_start = warmup_end
    t_end = t_start + plot_days * seconds_per_day

    t_eval = t_start + np.arange(
        plot_days * samples_per_day
    ) * dt_minutes * 60

    sol = solve_ivp(
        rhs,
        (t_start, t_end),
        warmup.y[:, -1],
        t_eval=t_eval,
        rtol=1e-6,
        atol=1e-8,
        max_step=300
    )

    if not sol.success:
        raise RuntimeError(sol.message)

    # 3. Extract sleep states
    Vm = sol.y[1]  # Assuming Vm is the second state

    sleep = Vm <= V_th

    # 4. Reshape into (days, samples_per_day)
    sleep_grid = sleep.reshape(
        plot_days, samples_per_day
    )

    return sleep_grid