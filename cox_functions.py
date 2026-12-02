import itertools

import pandas as pd
import numpy as np
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri
from rpy2.robjects.conversion import localconverter
import time
from pathlib import Path

from simulation_functions import simulate_dataset_in_batches


## pacakges import for benchmarks
from lifelines import CoxPHFitter, CoxTimeVaryingFitter
import torch.nn as nn
from torchsurv.loss.cox import neg_partial_log_likelihood
import xgboost as xgb

import torch as torch
from survivalgpu import CoxPHSurvivalAnalysis, simulate_dataset, ConstantCovariate, TimeDependentCovariate


CUDA_PACKAGES = ["survivalgpu", "torchsurv","xgboost"]

def make_constant_covariates(n, coef_list):
    """Builds a list of binary constant covariates for use with `simulate_dataset`.

    Args:
        n (int): the number of covariates to create.
        coef_list (list[float]): the Cox coefficient (log hazard ratio) for each
            covariate. Must contain at least `n` values.

    Returns:
        list[ConstantCovariate]: covariates named "constant_1", ..., "constant_n",
            each taking values 0 or 1 with equal probability (0.5/0.5).
    """
    return [
        ConstantCovariate(f"constant_{i+1}", coef=coef_list[i], values=[0, 1], weights=[0.5, 0.5])
        for i in range(n)
    ]


def make_td_covariates(n, coef_list):
    """Builds a list of time-dependent covariates for use with `simulate_dataset`.

    Args:
        n (int): the number of covariates to create.
        coef_list (list[float]): the Cox coefficient (log hazard ratio) for each
            covariate. Must contain at least `n` values.

    Returns:
        list[TimeDependentCovariate]: covariates named "time_dep_1", ..., "time_dep_n",
            each taking values among [0.5, 1.0, 1.5, 2.0].
    """
    return [
        TimeDependentCovariate(f"time_dep_{i+1}", values=[0.5, 1.0, 1.5, 2.0], coef=coef_list[i])
        for i in range(n)
    ]


def cox_r_survival(start, stop, event, covariates, dataset, ties):
    """Fits a Cox PH model with R's `survival::coxph`, via rpy2.

    Args:
        start (str or None): name of the "start" time column, or None for a
            single-record-per-subject (non time-varying) dataset.
        stop (str): name of the "stop"/event-time column.
        event (str): name of the event indicator column (1 = event, 0 = censored).
        covariates (list[str]): names of the covariate columns to include in the
            model formula.
        dataset (pandas.DataFrame): the input dataset.
        ties (str): the ties handling method, e.g. "breslow" or "efron".

    Returns:
        tuple[list[float], float]: the fitted coefficients (in the same order as
            `covariates`) and the computation time in seconds.
    """
    # Get covaraite formulat from covariate names
    covariate_formula = " + ".join(covariates)

    with localconverter(ro.default_converter + pandas2ri.converter):
        r_dataset = ro.conversion.py2rpy(dataset)

    ro.globalenv["dataset"] = r_dataset

    time_start = time.time()
    ro.r("library(survival)")
    if start == None:
        ro.r(f"fit <- coxph(Surv({stop}, {event}) ~ {covariate_formula}, data=dataset, ties='{ties}')")
    else:
        ro.r(f"fit <- coxph(Surv({start}, {stop}, {event}) ~ {covariate_formula}, data=dataset, ties='{ties}')")
    time_stop = time.time()
    computation_time = time_stop - time_start

    coef_list = [ro.r("coef(fit)")[i] for i in range(len(covariates))]
    return coef_list, computation_time


def cox_r_survival_bootstrap(start, stop, event, covariates, dataset, ties, patient, nbootstraps, n_cores=None):
    """Fits a Cox PH model with R's `survival::coxph`, then refits it on
    `nbootstraps` patient-level bootstrap resamples run in parallel.

    The resamples are run with `boot::boot(parallel = "snow")`, which starts
    `n_cores` fresh R worker processes for each call. `boot` resamples a
    one-row-per-patient table, and each drawn patient keeps all its rows,
    like the `survivalgpu` bootstrap.

    Args:
        start (str or None): name of the "start" time column, or None for a
            single-record-per-subject (non time-varying) dataset.
        stop (str): name of the "stop"/event-time column.
        event (str): name of the event indicator column (1 = event, 0 = censored).
        covariates (list[str]): names of the covariate columns.
        dataset (pandas.DataFrame): the input dataset.
        ties (str): the ties handling method, e.g. "breslow" or "efron".
        patient (str): name of the patient id column.
        nbootstraps (int): number of bootstrap resamples.
        n_cores (int, optional): number of R processes used for the
            resamples. Defaults to None, i.e. `parallel::detectCores()`.

    Returns:
        tuple[list[float], float]: the fitted coefficients on the original
            dataset (in the same order as `covariates`) and the computation
            time in seconds, covering the original fit and all the resamples.

    Raises:
        RuntimeError: if a bootstrap resample fails in R.
    """
    covariate_formula = " + ".join(covariates)
    surv = f"Surv({stop}, {event})" if start is None else f"Surv({start}, {stop}, {event})"

    with localconverter(ro.default_converter + pandas2ri.converter):
        r_dataset = ro.conversion.py2rpy(dataset)

    ro.globalenv["dataset"] = r_dataset
    ro.globalenv["n_cores"] = ro.r("parallel::detectCores()") if n_cores is None else int(n_cores)

    time_start = time.time()
    ro.r("library(survival)")
    ro.r("library(boot)")
    ro.r(f"""
        rows_by_patient <- split(seq_len(nrow(dataset)), dataset${patient})
        patients_df <- data.frame(id = seq_along(rows_by_patient))
        cox_boot_fun <- local({{
            dataset <- dataset
            rows_by_patient <- rows_by_patient
            function(p, i) {{
                library(survival)
                boot_data <- dataset[unlist(rows_by_patient[p$id[i]], use.names = FALSE), ]
                coef(coxph({surv} ~ {covariate_formula}, data = boot_data, ties = '{ties}'))
            }}
        }})
        boot_res <- boot(patients_df, cox_boot_fun, R = {int(nbootstraps)}, parallel = "snow", ncpus = n_cores)
        boot_ok <- is.numeric(boot_res$t) && !anyNA(boot_res$t)
    """)
    time_stop = time.time()
    computation_time = time_stop - time_start

    if not ro.r("boot_ok")[0]:
        raise RuntimeError("Some R bootstrap resamples failed")

    coef_list = [ro.r("boot_res$t0")[i] for i in range(len(covariates))]
    return coef_list, computation_time


def cox_survivalgpu(start, stop, event, covariates, dataset, ties, batchsize = 0, nbootstraps = 0, device ="cpu", dtype = np.float32, patient = None):
    """Fits a Cox PH model with `survivalgpu.CoxPHSurvivalAnalysis`.

    Args:
        start (str or None): name of the "start" time column, or None for a
            single-record-per-subject (non time-varying) dataset (an array of
            zeros is used as start times in that case).
        stop (str): name of the "stop"/event-time column.
        event (str): name of the event indicator column (1 = event, 0 = censored).
        covariates (list[str]): names of the covariate columns.
        dataset (pandas.DataFrame): the input dataset.
        ties (str): the ties handling method, e.g. "breslow" or "efron".
        batchsize (int, optional): batch size for the fit. Defaults to 0
            (no batching).
        nbootstraps (int, optional): number of bootstrap resamples. Defaults
            to 0 (no bootstrapping).
        device (str, optional): "cpu" or "cuda". Defaults to "cpu".
        dtype (numpy.dtype, optional): floating point precision used for the
            covariates array. Defaults to np.float32.
        patient (str, optional): name of the patient id column, so that
            bootstrap resamples draw whole patients rather than rows. Only
            used when `nbootstraps > 0`. Defaults to None.

    Returns:
        tuple[list[float], float]: the fitted coefficients of the first
            bootstrap sample (in the same order as `covariates`) and the
            computation time in seconds.
    """
    if nbootstraps > 0 and patient is not None:
        patient = pd.factorize(dataset[patient], sort=True)[0].astype(np.int64)
    else:
        patient = None
    start = np.array(dataset[start], dtype=np.int64) if start is not None else np.zeros(len(dataset), dtype=np.int64)
    stop = np.array(dataset[stop], dtype=np.int64)
    event = np.array(dataset[event], dtype=np.int64)
    # covariate is a list of covariate names, we need to get the corresponding columns from the dataset and put them in a numpy array
    covariates = np.array(dataset[covariates], dtype=np.float64)


    model = CoxPHSurvivalAnalysis(
        ties=ties,
        dtype=dtype,
        device=device,
        nbootstraps=nbootstraps,
        batchsize=batchsize,
    )

    time_start = time.time()

    model.fit(start = start, stop = stop, event = event, covariates = covariates, patient = patient)


    time_stop = time.time()
    computation_time = time_stop - time_start

    coef_list = model.coef_[0].tolist()
    return coef_list, computation_time




def cox_lifelines (start, stop, event, covariates, dataset, ties):
    """Fits a Cox PH model with `lifelines`.

    Uses `CoxPHFitter` for single-record-per-subject data, or
    `CoxTimeVaryingFitter` for time-varying (start/stop) data.

    Args:
        start (str or None): name of the "start" time column, or None to fit
            with `CoxPHFitter` (single-record-per-subject data).
        stop (str): name of the "stop"/event-time/duration column.
        event (str): name of the event indicator column (1 = event, 0 = censored).
        covariates (list[str]): names of the covariate columns to include in the
            model formula.
        dataset (pandas.DataFrame): the input dataset.
        ties (str): the ties handling method, e.g. "breslow" or "efron". Only
            used when `start` is None; "breslow" is not supported by
            `CoxTimeVaryingFitter`.

    Returns:
        tuple[list[float], float]: the fitted coefficients (in the same order as
            `covariates`) and the computation time in seconds.

    Raises:
        ValueError: if `start` is not None and `ties` is "breslow", since
            `CoxTimeVaryingFitter` does not support the Breslow ties method.
    """
    if start == None:
        model = CoxPHFitter(baseline_estimation_method="breslow")
        time_start = time.time()
        model.fit(
            df = dataset,
            duration_col = stop,
            event_col = event,
            formula = " + ".join(covariates)
        )
        time_stop = time.time()
        computation_time = time_stop - time_start

        coef_list = model.params_.tolist()

    else:
        if ties == "breslow":
            # liflines does not support breslow ties method for time-varying covariates, error
            error_message = "Lifelines does not support breslow ties method for time-varying covariates"
            raise ValueError(error_message)
        model = CoxTimeVaryingFitter()
        time_start = time.time()
        model.fit(
            df = dataset,
            start_col = start,
            stop_col = stop,
            event_col = event,
            formula = " + ".join(covariates)
        )
        time_stop = time.time()
        computation_time = time_stop - time_start

        coef_list = model.params_.tolist()

    return coef_list, computation_time




def cox_torchsurv(start, stop, event, covariates, dataset, ties, device=None):
    """Fits a Cox PH model with `torchsurv`, using a bias-free linear layer.

    The model is optimized by maximizing the Cox partial log-likelihood with
    L-BFGS. For time-varying (start/stop) data, an at-risk mask is built and
    the log hazard is broadcast across all subjects/times before computing the
    loss.

    Args:
        start (str or None): name of the "start" time column, or None for
            single-record-per-subject data.
        stop (str): name of the "stop"/event-time column.
        event (str): name of the event indicator column (1 = event, 0 = censored).
        covariates (list[str]): names of the covariate columns.
        dataset (pandas.DataFrame): the input dataset.
        ties (str): the ties handling method passed to
            `neg_partial_log_likelihood` (e.g. "efron").
        device (torch.device, optional): device to run on. Defaults to "cuda"
            if available, otherwise "cpu".

    Returns:
        tuple[list[float], float]: the fitted coefficients (in the same order as
            `covariates`) and the computation time in seconds.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X  = torch.tensor(dataset[covariates].values, dtype=torch.float32).to(device)
    t  = torch.tensor(dataset[stop].values,       dtype=torch.float32).to(device)
    ev = torch.tensor(dataset[event].values,      dtype=torch.bool).to(device)

    if start is not None:
        t0 = torch.tensor(dataset[start].values,  dtype=torch.float32).to(device)

    model = nn.Linear(X.shape[1], 1, bias=False).to(device)
    nn.init.zeros_(model.weight)

    optimizer = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=20,
        tolerance_grad=1e-7, tolerance_change=1e-9,
        line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()

        if start is None:
            log_hz = model(X).squeeze(1)
            loss = neg_partial_log_likelihood(log_hz, ev, t, ties_method=ties)
        else:
            log_hz_vec = model(X).squeeze(1)
            log_hz_mat = log_hz_vec.unsqueeze(1).expand(-1, len(t)).contiguous()

            at_risk = (t0.unsqueeze(1) < t.unsqueeze(0)) & \
                    (t.unsqueeze(0)  <= t.unsqueeze(1))

            log_hz_mat = log_hz_mat.masked_fill(~at_risk, float('-inf'))
            loss = neg_partial_log_likelihood(log_hz_mat, ev, t, ties_method=ties)

        loss.backward()
        return loss

    t0_time = time.perf_counter()
    optimizer.step(closure)
    elapsed = time.perf_counter() - t0_time

    coef_list = model.weight.data.squeeze().tolist()
    return coef_list, elapsed


def cox_xgboost(start, stop, event, covariates, dataset, device="cpu"):
    """Fits a Cox PH model with `xgboost`'s `survival:cox` objective (linear booster).

    Only single-record-per-subject (non time-varying) data is supported.

    Args:
        start (str or None): must be None; time-varying covariates are not
            supported.
        stop (str): name of the "stop"/event-time column.
        event (str): name of the event indicator column (1 = event, 0 = censored).
        covariates (list[str]): names of the covariate columns.
        dataset (pandas.DataFrame): the input dataset.
        device (str, optional): "cpu" or "cuda". Defaults to "cpu".

    Returns:
        tuple[list[float], float]: the fitted coefficients (in the same order as
            `covariates`, 0.0 for any covariate not used by the model) and the
            computation time in seconds.

    Raises:
        ValueError: if `start` is not None.
    """
    if start is not None:
        raise ValueError("cox_xgboost does not support time-varying covariates yet")

    X     = dataset[covariates].values
    t     = dataset[stop].values
    ev    = dataset[event].values.astype(int)

    # XGBoost Cox: positive = event, negative = censored
    label = np.where(ev == 1, t, -t)

    dtrain = xgb.DMatrix(X, label=label)

    params = {
        "objective"        : "survival:cox",
        "eval_metric"      : "cox-nloglik",
        "booster"          : "gblinear",
        "lambda"           : 0,
        "alpha"            : 0,
        "feature_selector" : "shuffle",
        "updater"          : "coord_descent",
        "device"           : device,
    }

    t0 = time.time()
    model = xgb.train(
        params,
        dtrain,
        num_boost_round = 20,
        verbose_eval    = False,
    )
    elapsed = time.time() - t0

    coef_list = [model.get_score(importance_type="weight").get(f"f{i}", 0.0)
                 for i in range(len(covariates))]

    return coef_list, elapsed


def run_package_cox(
        package_name,
        start, stop, event, covariates, dataset, ties,
        batchsize = 0, nbootstraps = 0, device ="cpu", dtype = np.float32
):
    """Dispatches a Cox PH fit to the requested package's implementation.

    Args:
        package_name (str): one of "survival", "survivalgpu", "lifelines",
            "torchsurv", "xgboost".
        start (str or None): name of the "start" time column, or None for
            single-record-per-subject data.
        stop (str): name of the "stop"/event-time column.
        event (str): name of the event indicator column (1 = event, 0 = censored).
        covariates (list[str]): names of the covariate columns.
        dataset (pandas.DataFrame): the input dataset.
        ties (str): the ties handling method, e.g. "breslow" or "efron"
            ("torchsurv" always uses "efron").
        batchsize (int, optional): batch size, only used by "survivalgpu".
            Defaults to 0.
        nbootstraps (int, optional): number of bootstrap resamples, only used
            by "survivalgpu". Defaults to 0.
        device (str, optional): "cpu" or "cuda". Defaults to "cpu".
        dtype (numpy.dtype, optional): floating point precision, only used by
            "survivalgpu". Defaults to np.float32.

    Returns:
        tuple[list[float], float]: the fitted coefficients (in the same order as
            `covariates`) and the computation time in seconds.

    Raises:
        ValueError: if `device` is "cuda" but CUDA is not available, if
            `device` is "cuda" but `package_name` does not support GPU
            (not in `CUDA_PACKAGES`), or if `package_name` is not recognized.
    """
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available on this machine")
    if device == "cuda" and package_name not in CUDA_PACKAGES:
        raise ValueError(f"Package {package_name} does not support GPU") 
    
    if package_name == "survival":
        return cox_r_survival(start, stop, event, covariates, dataset, ties)
    
    if package_name == "survivalgpu":
        return cox_survivalgpu(start, stop, event, covariates, dataset, ties, batchsize, nbootstraps, device, dtype)

    if package_name == "lifelines":
        return cox_lifelines(start, stop, event, covariates, dataset, ties)
    
    if package_name == "torchsurv":
        return cox_torchsurv(start, stop, event, covariates, dataset, ties="efron", device=device)
    if package_name == "xgboost":
        return cox_xgboost(start, stop, event, covariates, dataset)
    
    raise ValueError(f"Package {package_name} not recognized")



def run_benchmark_bootstraps(
        package_name,
        start, stop, event, covariates, dataset, ties,
        batchsize = 0, nbootstraps = 0, device ="cpu", dtype = np.float32,
        patient = "patients", n_cores = None,
):
    """Runs a Cox PH fit, optionally with bootstrapping, for benchmarking purposes.

    If `nbootstraps > 0`, the bootstrap resamples are really fit for
    "survivalgpu" (its own batched bootstrap, on CPU or GPU) and "survival"
    (resamples run in parallel over `n_cores` R processes, see
    `cox_r_survival_bootstrap`). For the other packages, a single fit
    without bootstraps is timed and its computation time is extrapolated by
    multiplying by `nbootstraps + 1`.

    Args:
        package_name (str): the package to use, see `run_package_cox`.
        start (str or None): name of the "start" time column, or None for
            single-record-per-subject data.
        stop (str): name of the "stop"/event-time column.
        event (str): name of the event indicator column (1 = event, 0 = censored).
        covariates (list[str]): names of the covariate columns.
        dataset (pandas.DataFrame): the input dataset.
        ties (str): the ties handling method, e.g. "breslow" or "efron".
        batchsize (int, optional): batch size, only used by "survivalgpu".
            Defaults to 0.
        nbootstraps (int, optional): number of bootstrap resamples. Defaults
            to 0.
        device (str, optional): "cpu" or "cuda". Defaults to "cpu".
        dtype (numpy.dtype, optional): floating point precision, only used by
            "survivalgpu". Defaults to np.float32.
        patient (str, optional): name of the patient id column, used to draw
            patient-level bootstrap resamples. Defaults to "patients".
        n_cores (int, optional): number of R processes for the "survival"
            bootstrap. Defaults to None, i.e. all the available cores.

    Returns:
        tuple[list[float], float]: the fitted coefficients (in the same order as
            `covariates`) and the (possibly extrapolated) computation time in
            seconds.
    """
    if nbootstraps > 0 and package_name == "survivalgpu":
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is not available on this machine")
        return cox_survivalgpu(start, stop, event, covariates, dataset, ties, batchsize, nbootstraps, device, dtype, patient)

    if nbootstraps > 0 and package_name == "survival":
        return cox_r_survival_bootstrap(start, stop, event, covariates, dataset, ties, patient, nbootstraps, n_cores)

    # Other packages, or no bootstraps: run a single fit and extrapolate if needed.
    coef_list, computation_time = run_package_cox(
        package_name=package_name,
        start=start,
        stop=stop,
        event=event,
        covariates=covariates,
        dataset=dataset,
        ties=ties,
        batchsize=0,
        nbootstraps=0,
        device=device,
        dtype=dtype,
    )

    if nbootstraps > 0:
        computation_time = computation_time * (nbootstraps + 1)

    return coef_list, computation_time



def run_cox_experiment(
    experiment_name,
    output_folder,
    n_patients_list,
    covariate_combination,
    beta_candidates,
    package_device_dtype_list,
    nbootstraps=0,
    batchsize_list=[0],
    n_iterations=3,
    max_time=365,
    seed=None,
    n_cores=None,
):
    """Benchmarks the computation time of Cox PH fits across packages.

    For each combination of `n_patients_list` x `covariate_combination`, a
    dataset is simulated with true coefficients drawn at random from
    `beta_candidates` (see `simulate_random_cox_dataset`), then fit
    `n_iterations` times with each (package, device, dtype) in
    `package_device_dtype_list`. Mean computation times are written
    incrementally to `<output_folder>/<experiment_name>.csv`.

    Args:
        experiment_name (str): name used for the output file name.
        output_folder (str or Path): directory where results are written
            (created if needed).
        n_patients_list (list[int]): numbers of patients to simulate.
        covariate_combination (list[tuple[int, int]]): list of
            (n_constant, n_time_dep) covariate-count combinations.
        beta_candidates (list[float]): candidate true regression coefficients
            (log-hazard-ratio scale) drawn at random for each covariate of
            each dataset.
        package_device_dtype_list (list[tuple[str, str, numpy.dtype]]): e.g.
            [("survivalgpu", "cuda", np.float32), ("survival", "cpu", np.float64)].
        nbootstraps (int, optional): number of bootstrap resamples. Defaults to 0.
        batchsize (int, optional): batch size, only used by "survivalgpu".
            Defaults to 0.
        n_iterations (int, optional): number of timed fits per package, the
            reported time is their mean. Defaults to 3.
        max_time (int, optional): maximum follow-up time for the simulated
            datasets. Defaults to 365.
        seed (int, optional): random seed, for reproducibility. Defaults to None.
        n_cores (int, optional): number of R processes used to run the
            "survival" bootstrap resamples in parallel. Defaults to None,
            i.e. all the available cores.

    Returns:
        pandas.DataFrame: one row per (dataset, package, device, dtype), with
            the mean computation time.
    """
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    output_path = output_folder / f"{experiment_name}.csv"

    df_results = []
    rng = np.random.default_rng(seed=seed)

    print(f"\n{'='*60}")
    print(f"Starting Cox experiment '{experiment_name}' | nbootstraps={nbootstraps} | n_iterations={n_iterations} | n_cores={n_cores}")
    print(f"{'='*60}")

    print("\nWarming up packages with 500 patients...")
    warmup_dataset = simulate_dataset(
        max_time=max_time,
        n_patients=500,
        list_covariates=make_constant_covariates(1, [np.log(1.5)]),
        compress=True,
        seed=seed,
    )
    for package, device, dtype in package_device_dtype_list:
        print(f"  warming up {package} | dtype={dtype.__name__} | device={device}")
        run_benchmark_bootstraps(
            package_name = package,
            start        = None,
            stop         = "stop",
            event        = "events",
            covariates   = ["constant_1"],
            dataset      = warmup_dataset,
            ties         = "efron",
            batchsize   = 0,
            nbootstraps = 0,
            device       = device,
            dtype        = dtype,
        )

    for n_patients, (n_constant, n_time_dep), batchsize in itertools.product(n_patients_list, covariate_combination, batchsize_list):
        t_sim_start = time.time()
        dataset, covariate_names, true_betas = simulate_random_cox_dataset(
            n_patients, n_constant, n_time_dep, beta_candidates, rng, max_time=max_time
        )
        t_sim = time.time() - t_sim_start

        print(f"\n--- n_patients={n_patients} | n_constant={n_constant} | n_time_dep={n_time_dep} ---")
        for name, beta in zip(covariate_names, true_betas):
            print(f"  {name}: beta={beta:.4f}")
        print(f"  dataset: {len(dataset)} rows | simulation time: {t_sim:.4f} seconds")

        for package, device, dtype in package_device_dtype_list:
            print(f"  > {package} | dtype={dtype.__name__} | device={device} | n_iterations={n_iterations}")

            total_time = 0
            for i in range(n_iterations):
                coef_list, iter_time = run_benchmark_bootstraps(
                    package_name = package,
                    start        = "start" if n_time_dep > 0 else None,
                    stop         = "stop",
                    event        = "events",
                    covariates   = covariate_names,
                    dataset      = dataset,
                    ties         = "efron",
                    batchsize   = batchsize,
                    nbootstraps = nbootstraps,
                    device       = device,
                    dtype        = dtype,
                    n_cores      = n_cores,
                )
                total_time += iter_time
                print(f"      iteration {i+1}/{n_iterations}: {iter_time:.4f} seconds")

            computation_time = total_time / n_iterations
            print(f"    mean time over {n_iterations} iterations: {computation_time:.4f} seconds")

            df_results.append({
                "experiment_name"             : experiment_name,
                "package"                     : package,
                "n_patients"                  : n_patients,
                "n_constant_covariates"       : n_constant,
                "n_time_dependent_covariates" : n_time_dep,
                "device"                      : device,
                "dtype"                       : dtype.__name__,
                "computation_time"            : computation_time,
            })

            pd.DataFrame(df_results).to_csv(output_path, index=False)

    return pd.DataFrame(df_results)


def make_covariates(n_constant, n_time_dep, betas):
    """Builds constant and time-dependent covariates from a flat list of betas.

    Shared by `run_cox_experiment` and `validation_experiment` so both build
    covariates the same way. The first `n_constant` betas are assigned to
    constant covariates, the remaining `n_time_dep` to time-dependent
    covariates, matching the order `make_constant_covariates` and
    `make_td_covariates` are concatenated in.

    Args:
        n_constant (int): the number of constant covariates to create.
        n_time_dep (int): the number of time-dependent covariates to create.
        betas (list[float]): coefficients (log hazard ratios), in
            [constant betas..., time-dependent betas...] order. Must contain
            exactly `n_constant + n_time_dep` values.

    Returns:
        tuple[list, list[str]]: (covariates, covariate_names), where
            `covariates` is a list of `ConstantCovariate`/`TimeDependentCovariate`
            instances and `covariate_names` are their names, in the same order.

    Raises:
        ValueError: if `n_constant + n_time_dep < 1`, or if `betas` does not
            contain exactly `n_constant + n_time_dep` values.
    """
    total_cov = n_constant + n_time_dep
    if total_cov < 1:
        raise ValueError("At least one covariate is required.")

    if len(betas) != total_cov:
        raise ValueError(f"betas must contain exactly {total_cov} values (got {len(betas)}).")

    covariates = make_constant_covariates(n_constant, betas[:n_constant]) + make_td_covariates(n_time_dep, betas[n_constant:])
    covariate_names = [c.name for c in covariates]

    return covariates, covariate_names


def simulate_random_cox_dataset(n_patients, n_constant, n_time_dep, beta_candidates, rng, max_time=365):
    """Simulates a dataset whose true coefficients are drawn at random.

    Shared by `run_cox_experiment` and `validation_experiment`. One beta per
    covariate is drawn with replacement from `beta_candidates`, then a dataset
    seed is drawn from `rng`. Datasets of 100000 patients or more are
    simulated in batches (see `simulate_dataset_in_batches`).

    Args:
        n_patients (int): the number of patients to simulate.
        n_constant (int): the number of constant covariates.
        n_time_dep (int): the number of time-dependent covariates.
        beta_candidates (list[float]): candidate true regression coefficients
            (log-hazard-ratio scale).
        rng (numpy.random.Generator): random generator used for the betas and
            the dataset seed.
        max_time (int, optional): maximum follow-up time. Defaults to 365.

    Returns:
        tuple[pandas.DataFrame, list[str], list[float]]: the simulated
            dataset, the covariate names, and the true betas (same order).
    """
    true_betas = rng.choice(beta_candidates, size=n_constant + n_time_dep, replace=True).tolist()
    covariates, covariate_names = make_covariates(n_constant, n_time_dep, true_betas)
    dataset_seed = int(rng.integers(0, 2**31))

    if n_patients >= 100000:
        dataset = simulate_dataset_in_batches(
            max_time=max_time,
            n_patients=n_patients,
            list_covariates=covariates,
            batchsize=50000,
            compress=True,
            seed=dataset_seed,
        )
    else:
        dataset = simulate_dataset(
            max_time=max_time,
            n_patients=n_patients,
            list_covariates=covariates,
            compress=True,
            seed=dataset_seed,
        )

    return dataset, covariate_names, true_betas


def validation_experiment(
    experiment_name,
    output_folder,
    n_patients_list,
    covariate_combination,
    beta_candidates,
    n_simulations=1,
    ties_list=("breslow", "efron"),
    max_time=365,
    seed=None,
    dtype=np.float32,
):
    """Compares `survivalgpu` and R's `survival` Cox coefficients on simulated datasets.

    For each combination of `n_patients_list` x `covariate_combination`, runs
    `n_simulations` simulations with randomly drawn true coefficients, fits a
    Cox PH model with both "survival" (R) and "survivalgpu" for each ties method
    in `ties_list`, and records the absolute and relative differences between
    the two packages' coefficients. Results (one row per covariate) are written
    incrementally to `<output_folder>/<experiment_name>.csv`. A per-combination
    summary, aggregating the per-simulation mean differences, is written to
    `<output_folder>/<experiment_name>_summary.csv`.

    Args:
        experiment_name (str): name used for the output file names.
        output_folder (str or Path): directory where results are written
            (created if needed).
        n_patients_list (list[int]): numbers of patients to simulate.
        covariate_combination (list[tuple[int, int]]): list of
            (n_constant, n_time_dep) covariate-count combinations.
        beta_candidates (list[float]): candidate true regression coefficients
            (log-hazard-ratio scale) drawn at random for each covariate of
            each simulation.
        n_simulations (int, optional): number of simulations per combination.
            Defaults to 1.
        ties_list (str or tuple[str], optional): ties handling method(s) to
            evaluate, e.g. "breslow" and/or "efron". Defaults to
            ("breslow", "efron").
        max_time (int, optional): maximum follow-up time for the simulated
            datasets. Defaults to 365.
        seed (int, optional): random seed, for reproducibility. Defaults to None.
        dtype (numpy.dtype, optional): floating point precision used by
            `survivalgpu`. Defaults to np.float32.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame]: the detailed per-covariate
            results, and the per-combination summary (mean/median/max of the
            mean absolute and relative differences across simulations).
    """
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    output_path = output_folder / f"{experiment_name}.csv"

    print(f"\n{'=' * 60}")
    print(f"Starting Cox validation experiment '{experiment_name}' | n_simulations={n_simulations} | ties_list={ties_list}")
    print(f"{'=' * 60}")

    rows = []

    if isinstance(ties_list, str):
        ties_list = [ties_list]
    ties_list = list(ties_list)

    rng = np.random.default_rng(seed=seed)

    combo_iter = itertools.product(n_patients_list, covariate_combination)
    for combo_idx, (n_patients, (n_constant, n_time_dep)) in enumerate(combo_iter):
        print(f"\n{'=' * 60}")
        print(f"Running n_patients={n_patients}, n_constant={n_constant}, n_time_dep={n_time_dep}")
        print(f"{'=' * 60}")

        for sim in range(n_simulations):
            sim_start = time.time()
            dataset, cov_names, true_betas = simulate_random_cox_dataset(
                n_patients, n_constant, n_time_dep, beta_candidates, rng, max_time=max_time
            )
            print(f"\n--- Simulation {sim + 1}/{n_simulations} | true_betas={[round(b, 4) for b in true_betas]} ---")

            start_col = "start" if n_time_dep > 0 else None

            for ties in ties_list:
                beta_r, _ = run_package_cox(
                    package_name="survival",
                    start=start_col,
                    stop="stop",
                    event="events",
                    covariates=cov_names,
                    dataset=dataset,
                    ties=ties,
                )

                beta_gpu, _ = run_package_cox(
                    package_name="survivalgpu",
                    start=start_col,
                    stop="stop",
                    event="events",
                    covariates=cov_names,
                    dataset=dataset,
                    ties=ties,
                    device="cuda" if torch.cuda.is_available() else "cpu",
                    dtype=dtype,
                )

                abs_diffs = [abs(beta_gpu[i] - beta_r[i]) for i in range(len(cov_names))]
                rel_diffs = [
                    abs(beta_gpu[i] - beta_r[i]) / abs(beta_r[i]) if beta_r[i] != 0 else np.nan
                    for i in range(len(cov_names))
                ]
                mean_abs_diff = float(np.mean(abs_diffs)) if abs_diffs else np.nan
                mean_rel_diff = float(np.nanmean(rel_diffs)) if rel_diffs else np.nan

                print(f"  ties={ties:<8} | mean_abs_diff={mean_abs_diff:.3e} | mean_rel_diff={mean_rel_diff:.3e}")

                for i, cov in enumerate(cov_names):
                    rows.append({
                        "experiment_name": experiment_name,
                        "simulation": sim,
                        "ties": ties,
                        "n_patients": n_patients,
                        "n_constant_covariates": n_constant,
                        "n_time_dependent_covariates": n_time_dep,
                        "covariate": cov,
                        "true_beta": true_betas[i],
                        "beta_survival": beta_r[i],
                        "beta_survivalgpu": beta_gpu[i],
                        "abs_diff": abs_diffs[i],
                        "rel_diff": rel_diffs[i],
                        "mean_abs_diff": mean_abs_diff,
                        "mean_rel_diff": mean_rel_diff,
                        "dtype": dtype.__name__,
                    })


                pd.DataFrame(rows).to_csv(output_path, index=False)

            print(f"  simulation time: {time.time() - sim_start:.4f} seconds")

    df = pd.DataFrame(rows)

    # Summary: aggregate per simulation first, then across simulations
    df_summary = (
        df.drop_duplicates(
            subset=["simulation", "ties", "n_patients", "n_constant_covariates", "n_time_dependent_covariates"],
            keep="first"
        )
        .groupby(["ties", "n_patients", "n_constant_covariates", "n_time_dependent_covariates"], as_index=False)
        .agg(
            mean_of_mean_abs_diff=("mean_abs_diff", "mean"),
            median_of_mean_abs_diff=("mean_abs_diff", "median"),
            max_of_mean_abs_diff=("mean_abs_diff", "max"),
            mean_of_mean_rel_diff=("mean_rel_diff", "mean"),
            median_of_mean_rel_diff=("mean_rel_diff", "median"),
            max_of_mean_rel_diff=("mean_rel_diff", "max"),
            n_simulations=("simulation", "count"),
        )
    )
    summary_path = output_folder / f"{experiment_name}_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    print(f"Summary results saved to {summary_path}")
    print(f"Validation results saved to {output_path}")

    return df, df_summary
