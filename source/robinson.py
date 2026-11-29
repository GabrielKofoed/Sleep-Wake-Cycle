"""
For reproducing the results of Robinson 2008


To do
    - Proper references to the original paper

"""



import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass



# =================================================================================
#                                   Helpers
# =================================================================================


# ======= Model Functions ========
def circadian(t, c0, alpha):
    """
    Circadian function for the two-process model of sleep.
    
    Parameters
    ---------------------------
    t : array-like
        Time variable.
    c0 : float
        Baseline value of the circadian function.
    alpha : float
        Phase shift of the circadian function.
    omega : float
        Angular frequency of the circadian function.
        
    Returns
    ---------------------------
    float or array-like
        Value of the circadian function at time t.
    """
    omega = 2 * np.pi / (24*3600)
    return c0 + np.cos(omega * (t - alpha))

def sigmoid(V):
    """
    Sigmoid function for the homeostatic sleep drive.
    
    Parameters
    ---------------------------
    t : float or array-like
        Time variable.
    V : float
    theta : float

    Returns
    ---------------------------
    float or array-like
        Value of the sigmoid function at time t.
    """
    Q_max = 100
    theta = 10
    sigma = 3

    return Q_max / (1 + np.exp(-(V - theta) / sigma))


# ======= Model Parameters and Initial Conditions ========

# --------- Parameters ------------

@dataclass(frozen=True)
class Parameters:
    """ Dataclass containing parameters. New nominal values by default.
    Alpha is chosen such that the simulation starts at waking
    

    Methods
    --------------------
    old_nominal
        - If this method is called, the old nominal parameter values will be used instead
    """
    # All time quantities are in seconds
    v_vc: float  = -2.9
    v_vh: float  = 1
    chi: float   = 45*3600
    mu: float     = 4.4
    c0: float    = 4.5
    alpha: float = 9.5*3600

    Q_max: float = 100
    theta: float = 10
    sigma: float = 3
    A: float     = 1.3
    v_vm: float  = -2.1
    v_mv: float  = -1.8
    tau_m: float = 10
    tau_v: float = 10 

    @classmethod
    def old_nominal(cls):
        return cls(
            v_vc  = -3.2,
            v_vh  = 0.19,
            chi   = 11*3600,
            mu    = 3.6,
            c0    = 1.0,
            A     = 1,
            v_vm  = -1.9,
            v_mv  = -1.9,
        )
    

# ------------- Initial Conditions -----------------

def wake_conditions(old_nominal = False):
    """Initial conditions corresponding to the moment of wakening.
    Initial conditions corresponding to waking differs between whether the old nominal or new nominal parameters are used.

    Parameters
    -------------------------
    old_nominal: boolean
        Whether to return initial conditions corresponding to waking for old nominal values. False by default, meaning the new nominal parameters are used
    
        
    Returns
    -------------------------
    initials: list
        - list of inital conditions [Vv_0, Vm_0, H_0]
    """
    if old_nominal:
        return [3.4421, -1.2230, 7.7920]
    else:
        return [-4.09, 0.9041, 12.17]


def recovery_conditions(t_deprivation):
    """Initial conditions at the beginning of recovery.
    This includes the conditions of Vv and Vm from when sleep begins. It also includes H_0, which is calculated based on the desired amount of sleep deprivation.
    Initial conditions corresponding to recovery onset are only defined for the new nominal parameters.

    Parameters
    -------------------------
    t_deprivation: float
        - Time of sleep deprivation in hours (total time awake)

    Returns
    -------------------------
    recovery_initials: list
        - list of inital conditions corresponding to beginning of recovery (Vv_0, Vm_0)
    """

    # Calculate the somnogen buildup at the end of the deprivation period
    Vm_0, H_0 = 1.20,  13.96 # Initial conditions corresponding to waking
    mu = 4.4
    chi = 45
    Qm = sigmoid(Vm_0)
    t = t_deprivation - 8 # At beginning of sleep deprivation, the somnogen level is already elevated due to the 8 hours of normal wakefulness. Therefore, we subtract 8 hours from the total deprivation time to get the effective time of forced wakefulness.

    H_recovery =  mu * Qm + (H_0 - mu*Qm)*np.exp(-t/chi) 

    return [-12.52, 1.20, H_recovery] # Vv_0, Vm_0, H_0 at beginning of recovery


# --------------- Sleep Bouts and Durations -----------------

def get_sleep_bouts(t, Vm, threshold=0.0):
    """
    Find continuous sleep bouts defined by Vm < threshold.

    Returns
    -------
    bouts : list of tuples
        [(sleep_onset, wake_time), ...] in hours.
    """

    sleeping = Vm < threshold
    bouts = []
    sleep_onset = None

    # Handle case where simulation starts asleep
    if sleeping[0]:
        sleep_onset = t[0]

    # Find crossings
    for i in range(len(t) - 1):

        if sleeping[i] != sleeping[i + 1]:

            # Linear interpolation to estimate exact crossing time
            t_cross = (
                t[i]
                + (threshold - Vm[i])
                * (t[i + 1] - t[i])
                / (Vm[i + 1] - Vm[i])
            )

            # Wake -> sleep
            if not sleeping[i] and sleeping[i + 1]:
                sleep_onset = t_cross

            # Sleep -> wake
            elif sleeping[i] and not sleeping[i + 1]:
                if sleep_onset is not None:
                    bouts.append((sleep_onset/3600, t_cross/3600))
                    sleep_onset = None

    return bouts


def get_sleep_duration(bouts):
    """
    Calculate the sleep duration for every bout of sleep.

    Parameters
    ----------
    bouts : list of tuples
        [(sleep_onset, wake_time), ...] in hours.

    Returns
    -------
    sleep_durations : list of floats
        Sleep durations for each bout in hours.
    """
    sleep_durations = [wake_time - sleep_onset for sleep_onset, wake_time in bouts]
    
    return sleep_durations


# =================================================================================
#                            Model Implementation & Simulation
# =================================================================================

def AAS(t, state, model_parameters, forced_wake = False, circadian_mode = 'normal'):
    """
    Ascending Arousal System model of sleep regulation by Robinson(2008).

    With forced wake where dVm/dt= dVv/dt = 0

    Parameters
    ----------
    t : float
        Time in seconds.
    state : list
        State variables.
        - Vv: mean cell body potential of the VLPO
        - Vm: mean cell body potential of the MA group
        - H: homeostatic sleep drive
    model_parameters : dataclass
        Weights
        - v_vc: weight of the circadian drive
        - v_vh: weight of the homeostatic drive
        - v_vm: weight from the VLPO to the MA group
        - v_mv: weight from the MA group to the VLPO
        Time Constants
        - tau_m: time constant for the MA group
        - tau_v: time constant for the VLPO
        - chi: time constant for the somnogen clearance
        Circadian constants
        - c0: sinusoid offset
        - alpha: circadian phase shift
        Sigmoid constants
        - sigma: used to calculate standard deviation
        - Q_max: maximal firing rate
        - theta: mean firing threshold
        Other constants
        - mu: used for the homeostatic sleep drive
        - A: constant input to the MA group from the ACh
        Forced wake times
        - wake_times: list of times when the individual is forced to be awake
    forced_wake: bool
        - If True, the model will enforce wakefulness by setting dVm/dt=dVv/dt=0. False by default.
    circadian_mode: str
        - To test the effect of circadian drive to the model. 
        Can be 'normal' where the circadian drive is applied as normal; 
        'constant' where the oscillations are removed, but the constant input c0 is kept; 
        or 'none' where the circadian drive is completely blocked


    Returns
    -------
    dstate_dt : list
        Derivatives of state variables [dVv/dt, dVm/dt, dH/dt].
    """


    Vv, Vm, H = state

    # -- Parameters --
    v_vc = model_parameters.v_vc
    v_vh = model_parameters.v_vh
    v_vm = model_parameters.v_vm
    v_mv = model_parameters.v_mv

    tau_m = model_parameters.tau_m
    tau_v = model_parameters.tau_v
    chi = model_parameters.chi

    c0 = model_parameters.c0
    alpha = model_parameters.alpha

    sigma = model_parameters.sigma
    Q_max = model_parameters.Q_max
    theta = model_parameters.theta

    mu = model_parameters.mu
    A = model_parameters.A

    omega = 2 * np.pi / (24*3600)  # Circadian period

    # -- Forced wake --
    # -- Equations --
    # Sigmoidal functions
    Q_v = Q_max / (1 + np.exp(-(Vv - theta) / sigma))
    Q_m = Q_max / (1 + np.exp(-(Vm - theta) / sigma))

    # Drive
    # Circadian drive
    if circadian_mode == 'normal':
        C = c0 + np.cos(omega * (t - alpha))
    elif circadian_mode == 'constant':
        # Remove circadian oscillation, but keep constant background input
        C = c0
    elif circadian_mode == "none":
        # Remove all circadian input
        C = 0.0
    else:
        raise ValueError(
            "circadian_mode must be 'normal', 'constant', or 'none'"
        )
    
    D = v_vc*C + v_vh*H

    # Differential equations
    dVv_dt = (-Vv + v_vm*Q_m + D)/tau_v
    dVm_dt = (-Vm + A + v_mv*Q_v )/tau_m
    dH_dt = (-H + mu*Q_m)/chi

    # Enforce wakefulness
    if forced_wake:
        dVv_dt = 0.0
        dVm_dt = 0.0

    return dVv_dt, dVm_dt, dH_dt

def simulate(
    t_span, initials, params, forced_wake=False, circadian_mode = 'normal', **solver_options
):
    """"
    Runs a simulation of the AAS model using the given parameters and initial conditions.

    Parameters:
    -----------
    t_span : tuple
        A tuple containing the start and end times of the simulation (in seconds).
    initials : list
        A list containing the initial conditions for the state variables [Vv, Vm, H].
    params : Parameters
        An instance of the Parameters dataclass containing the model parameters.
    forced_wake : bool, optional
        If True, the model will enforce wakefulness by setting dVm/dt=dVv/dt=0. False by default.
    circadian_mode: str
        - To test the effect of circadian drive to the model. 
        Can be 'normal' where the circadian drive is applied as normal; 
        'constant' where the oscillations are removed, but the constant input c0 is kept; 
        or 'none' where the circadian drive is completely blocked
    **solver_options
        Additional options to pass to the solver.

    Returns
    -----------------------
    solution: tuple
        - (solution.t, solution.y, solution.C)
    
    """
    
    options = {"method": "RK45", "max_step": 1}
    options.update(solver_options)

    solution = solve_ivp(
        AAS,
        t_span,
        initials,
        args=(params, forced_wake, circadian_mode),
        **options,
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    if circadian_mode == 'normal':
        solution.C = circadian(solution.t, params.c0, params.alpha)
    elif circadian_mode == 'constant':
        solution.C = np.zeros_like(solution.t) + params.c0
    elif circadian_mode == 'none':
        solution.C = np.zeros_like(solution.t)

    return solution.t, solution.y, solution.C

def simulate_forced_wake(params, initials, deprivation_day: int, deprivation_time, recovery_time, circadian_mode = 'normal', **solver_options):
    """
    Simulates three phases:
        1. Normal sleep-wake cycle beginning at waking. Goes on for a specified amount of days.
        2. Forced wake for a specified amount of time. Begins at peak circadian drive for the specified day
        3. Return to normal sleep-wake cycle for a specified amount of time.
    It is assumed that the simulation begins at waking. Thus, alpha must be equal to 34260 and initial conditions must correspond to waking.

    Parameters 
    -----------------
    params: Dataclass or namedtuple
        - Simulation parameters
    initials: list
        - List of initial conditions. Must correspond to waking. Can be aquired with wake_conditions()
    deprivation_day: int
        - On which day to begin sleep deprivation. 0 corresponds to first day.
    deprivation_time: float
        - Amount of sleep deprivation in hours. Represents the total continous time of wake, not time from onset of deprivation (mid day).
    recovery_time: float
        - Amount of recovery in hours
    circadian_mode: str
        - To test the effect of circadian drive to the model. 
        Can be 'normal' where the circadian drive is applied as normal; 
        'constant' where the oscillations are removed, but the constant input c0 is kept; 
        or 'none' where the circadian drive is completely blocked 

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
    # Control
    if params.alpha != 9.5*3600:
        raise ValueError("Simulation must begin at waking, i.e. alpha = 9.5*3600")
    if (
        not isinstance(deprivation_day, (int, np.integer))
        or deprivation_day < 0
    ):
        raise ValueError("deprivation_day must be a nonnegative integer.")
    if solver_options.get("t_eval") is not None:
        raise ValueError("This function does not support t_eval.")
    
    # Boolean value indicating whether a given segments includes forced wake or not 
    FORCED = 1
    NONFORCED = 0

    # Simulation times
    period = 24 * 3600
    t_peak = 9.5*3600 # Time of peak circadian drive after waking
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
            AAS,
            (start, end),
            state,
            args=(params, forced, circadian_mode),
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
    C  = circadian(t, params.c0, params.alpha)

    return t, y, C, t_end





def recovery_sleep_durations(
    deprivation_t,
    threshold=0.0,
    recovery_days=4,
    **solver_options
):
    """
    Simulate and return sleep durations for the first three recovery nights after a specified amount of sleep deprivation.

    Parameters
    ---------------------
    deprivation_t: float
        - Time of total waking in hours
    threshold: float
        - Threshold for sleep onset in Vm. By default, sleep is defined as Vm < 0.0 mV.
    recovery_days: int
        - Number of days to simulate recovery sleep. By default, 4 days are simulated.

    Returns
    ---------------
    durations: list of floats
        - Sleep durations for the first three recovery nights in hours.

    """

    # Used new nominal parameters with alpha value corresponding to sleep onset
    params = Parameters(alpha = 16.87 * 3600)

    # State after forced wake
    state = recovery_conditions(
        deprivation_t
    )


    # Simulation
    t_end = recovery_days * 24 * 3600
    options = {"method": "RK45", "max_step": 60}
    options.update(solver_options)

    sol = solve_ivp(
        AAS,
        (0, t_end),
        state,
        args=(params, False, 'normal'),
        **options
    )

    bouts = get_sleep_bouts(
        sol.t,
        sol.y[1],
        threshold=threshold
    )

    durations = np.array([
        (wake - onset)
        for onset, wake in bouts
    ])

    if len(durations) < 3:
        raise RuntimeError(
            f"Only {len(durations)} complete sleep bouts found."
        )

    return durations[:3]