%% NMPC with Pre-trained PINN Surrogate Model
% Loads a saved PINN model and uses it as the predictor inside NMPC.
% No retraining. Computational time is tracked at every stage.

clear all;
clc;

tic_total = tic;   % Start overall timer

%% =========================================================
% STEP 1: LOAD PRE-TRAINED PINN MODEL
% ===========================================================

fprintf('Loading pre-trained PINN model...\n');

load('trained_pinn_model.mat', ...
    'net', ...
    'h_scale', 'h_shift', ...
    'I_scale', 'I_shift', ...
    'T_scale', 'T_shift', ...
    'Z_scale', 'Z_shift');

fprintf(' Loaded trained PINN model.\n\n');

%% =========================================================
% STEP 2: LOAD DATASET (for normalization reference only)
% No training is done — dataset is only used to
% recover time/depth/irrigation scaling bounds
% ===========================================================

fprintf('Loading dataset for scaling reference...\n');

data = readtable("C:\Users\HP\Documents\Btech Project\Richards_PINN_dataset_final_timesteps_final.csv");

time = data.time(:)';
depth = data.depth(:)';
irrigation = data.irrigation(:)';
theta_true = data.theta(:)';
h_true = data.H(:)';

nodes = 26;
N = length(time);

num_timesteps = N / nodes;

% Same train split as PINN training (to know where MPC starts)

train_t = 3000;

train_idx = 1 : train_t * nodes;

% Time step resolution from dataset

T_max = max(time);
T_min = min(time);

Z_min = min(depth);

dt_pinn = (T_max - T_min) / num_timesteps;

% physical time per MPC step

fprintf(' Dataset loaded. dt_pinn = %.4e s\n\n', dt_pinn);

%% =========================================================
% STEP 3: SOIL PHYSICS GLOBALS
% ===========================================================

global theta_s theta_r alpha n Ks Kc ET0 zr

theta_s = 0.41;
theta_r = 0.065;

alpha = 7.5;
n = 1.89;

Ks = 1.23e-5;

Kc = 0.88;
ET0 = 3.10e-8;

zr = -0.13;

%% =========================================================
% STEP 4: NMPC PARAMETERS
% ===========================================================

Np = 10;   % Prediction horizon (steps)
Nc = 5;    % Control horizon (steps, Nc <= Np)

theta_setpoint = 0.31;   % Target surface soil moisture (-)

Q_weight  = 100;   % Tracking weight
R_weight  = 1e8;   % Input magnitude penalty
dR_weight = 1e8;   % Delta-input penalty (smoothness)

I_min_mpc = 1e-7;   % Min irrigation rate [m/s]
I_max_mpc = 8e-5;   % Max irrigation rate [m/s]

N_sim = 30;   % Total MPC simulation steps

% Surface node: depth = Z_min → z_n = 0

z_surface_n = (min(depth) - Z_min) / (max(depth) - Z_min);

% = 0.0

% MPC starts from the last time point in the training window

t_start_phys = time(train_idx(end));

t_mpc_n = (t_start_phys - T_min) / T_scale;

% normalized start time

%% =========================================================
% STEP 5: PREALLOCATE LOGS
% ===========================================================

theta_surface_log = zeros(N_sim+1, 1);

H_surface_log = zeros(N_sim+1, 1);

I_applied_log = zeros(N_sim, 1);

comp_time_log = zeros(N_sim, 1);

% per-step fmincon time

%% =========================================================
% STEP 6: INITIAL SURFACE STATE FROM PINN
% ===========================================================

I_prev = I_min_mpc;

I_init_n = (I_prev - I_shift) / I_scale;

X_init = dlarray([t_mpc_n; z_surface_n; I_init_n], 'CB');

h0_pred = extractdata(forward(net, X_init)) * h_scale + h_shift;

theta_surface_log(1) = calc_soil_moisture(h0_pred);

H_surface_log(1) = h0_pred;

fprintf('=== NONLINEAR MPC WITH PINN SURROGATE STARTED ===\n');

fprintf('Setpoint surface theta = %.4f\n', theta_setpoint);

fprintf('Sim steps = %d | Np = %d | Nc = %d\n', ...
    N_sim, Np, Nc);

fprintf('Initial surface theta = %.4f | Initial H = %.5f\n\n', ...
    theta_surface_log(1), H_surface_log(1));

%% =========================================================
% STEP 7: fmincon OPTIONS
% ===========================================================

fmincon_opts = optimoptions('fmincon', ...
    'Display', 'off', ...
    'Algorithm', 'sqp', ...
    'MaxIterations', 80, ...
    'MaxFunctionEvaluations', 2000, ...
    'StepTolerance', 1e-7, ...
    'OptimalityTolerance', 1e-6);

tic_mpc_total = tic;

% Start MPC loop timer

%% =========================================================
% STEP 8: MAIN MPC LOOP
% ===========================================================

for k = 1:N_sim

    fprintf('MPC step %3d / %d | theta_surface = %.4f | H_surface = %.5f\n', ...
        k, N_sim, theta_surface_log(k), H_surface_log(k));

    % ---- Initial guess: hold previous irrigation ----

    U0 = I_prev * ones(Nc, 1);

    % ---- Cost function (closure over current state) ----

    cost_fn = @(U) pinn_nmpc_cost(U, t_mpc_n, ...
        Np, Nc, ...
        theta_setpoint, Q_weight, R_weight, dR_weight, ...
        net, h_scale, h_shift, I_scale, I_shift, T_scale, ...
        z_surface_n, dt_pinn, I_prev);

    lb = I_min_mpc * ones(Nc, 1);

    ub = I_max_mpc * ones(Nc, 1);

    % ---- Solve OCP and time it ----

    tic_step = tic;

    [U_opt, J_opt] = fmincon(cost_fn, U0, [], [], [], [], ...
        lb, ub, [], fmincon_opts);

    comp_time_log(k) = toc(tic_step);

    % ---- Apply first control move ----

    I_apply = U_opt(1);

    I_prev = I_apply;

    I_applied_log(k) = I_apply;

    % ---- Advance time one step ----

    t_mpc_n = t_mpc_n + dt_pinn / T_scale;

    % ---- Query PINN for next surface state ----

    I_apply_n = (I_apply - I_shift) / I_scale;

    X_next = dlarray([t_mpc_n; z_surface_n; I_apply_n], 'CB');

    h_next = extractdata(forward(net, X_next)) * h_scale + h_shift;

    theta_surface_log(k+1) = calc_soil_moisture(h_next);

    H_surface_log(k+1) = h_next;

    fprintf(' -> I_applied = %.3e m/s | J_opt = %.4f | Opt. Time = %.3f s\n', ...
        I_apply, J_opt, comp_time_log(k));

end

mpc_loop_time = toc(tic_mpc_total);

total_time = toc(tic_total);

%% =========================================================
% STEP 9: COMPUTATIONAL TIME SUMMARY
% ===========================================================

fprintf('\n===========================================\n');

fprintf(' COMPUTATIONAL TIME SUMMARY \n');

fprintf('===========================================\n');

fprintf(' MPC Loop Total Time : %8.2f s (%.2f min)\n', ...
    mpc_loop_time, mpc_loop_time/60);

fprintf(' Average Time per Step : %8.3f s\n', ...
    mean(comp_time_log));

fprintf(' Minimum Time per Step : %8.3f s\n', ...
    min(comp_time_log));

fprintf(' Maximum Time per Step : %8.3f s\n', ...
    max(comp_time_log));

fprintf(' Std Dev per Step : %8.3f s\n', ...
    std(comp_time_log));

fprintf(' Total Execution Time : %8.2f s (%.2f min)\n', ...
    total_time, total_time/60);

fprintf('===========================================\n');

fprintf('=== MPC SIMULATION COMPLETE ===\n\n');

%% =========================================================
% STEP 10: PLOTS
% ===========================================================

time_axis_state = 0:N_sim;

time_axis_input = 1:N_sim;

figure('Name','PINN-NMPC Results', ...
    'NumberTitle','off', ...
    'Color','w');

% Panel 1: Surface soil moisture tracking

subplot(2,1,1);

plot(time_axis_state, theta_surface_log, ...
    'b-o', ...
    'LineWidth', 1.8, ...
    'MarkerSize', 5);

hold on;

yline(theta_setpoint, ...
    'r--', ...
    'LineWidth', 1.8, ...
    'Label', 'Setpoint');

xlabel('MPC Time Step');

ylabel('\theta_{surface} (-)');

title('Surface Soil Moisture – Setpoint Tracking');

legend('PINN-Simulated \theta', ...
    'Setpoint', ...
    'Location', 'best');

grid on;

% Panel 2: Irrigation input

subplot(2,1,2);

stairs(time_axis_input, I_applied_log, ...
    'k-', ...
    'LineWidth', 1.8);

xlabel('MPC Time Step');

ylabel('I_{val} (m/s)');

title('Optimal Irrigation Input Applied by MPC');

ylim([I_min_mpc * 0.9, I_max_mpc * 1.1]);

grid on;

sgtitle('Nonlinear MPC with Pre-trained PINN Surrogate – Soil Moisture Control', ...
    'FontSize', 13, ...
    'FontWeight', 'bold');

%% =========================================================
% LOCAL FUNCTION: PINN NMPC COST
% ===========================================================

function J = pinn_nmpc_cost(U, t_start_n, ...
    Np, Nc, ...
    setpoint, Q, R, dR, ...
    net, h_scale, h_shift, ...
    I_scale, I_shift, T_scale, ...
    z_surface_n, dt_pinn, I_prev)

J = 0;

% plain double accumulator

t_n = t_start_n;

% plain double

I_last = I_prev;

% plain double

for p = 1:Np

    % Select control input

    if p <= Nc

        u_p = U(p);

    else

        u_p = U(Nc);

    end

    % Advance time

    t_n = t_n + dt_pinn / T_scale;

    % Normalize irrigation

    u_p_n = (u_p - I_shift) / I_scale;

    t_n_in = t_n;

    z_n_in = z_surface_n;

    % Query PINN

    X_pred = dlarray(double([t_n_in; z_n_in; u_p_n]), 'CB');

    try

        h_raw = forward(net, X_pred);

        h_pred = double(extractdata(h_raw)) ...
            * double(h_scale) + double(h_shift);

        theta_surf = double(calc_soil_moisture(h_pred));

    catch

        J = 1e12;

        return;

    end

    % Cost terms

    e_p = theta_surf - setpoint;

    du_p = u_p - I_last;

    J = J + Q * e_p^2 ...
          + R * u_p^2 ...
          + dR * du_p^2;

    I_last = u_p;

end

J = double(J);

end

% ===========================================
% COMPUTATIONAL TIME SUMMARY
% ===========================================
% MPC Loop Total Time    :   17.38 s (0.29 min)
% Average Time per Step  :    0.577 s
% Minimum Time per Step  :    0.263 s
% Maximum Time per Step  :    5.685 s
% Std Dev per Step       :    0.999 s
% Total Execution Time   :   22.21 s (0.37 min)
% ===========================================