% ================= DATASET GENERATION FOR PINN =================
clear
clc

rng(42)

%% ================= CONSTANTS =================
global delZ theta_s theta_r alpha n Ks ET0 Z_r Kc H1 I_val H2 P_t  

alpha = 7.5;
Kc = 0.88;
ET0 = 3.10e-08;
Z_r = -0.13;
Ks = 1.23e-5;

theta_s = 0.41;
theta_r = 0.065;
n = 2;
delZ = 0.0192;

P_t = 0;

%% ================= GRID =================
n_nodes = 26;

%% ================= INITIAL CONDITION =================
H_initial  = 1e-5 * ...
    [0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 ...
     0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 ...
     0.5 0.5 0.5 1.5]';

time_span = [0 0.1];

%% ================= DATASET SETTINGS =================
final_length = 4000;   % single long simulation

signal_library = generate_signal_library(500,60);

depth_vec = (0:n_nodes-1)*delZ;

data = [];

%% ================= SOLVER OPTIONS =================
H1 = 0.00005;
options = optimoptions('fsolve','Display','off','StepTolerance',1e-6);

%% ================= IRRIGATION PROFILE =================
irrigation_profile = build_final_irrigation(signal_library,final_length);

%% ================= MAIN SIMULATION LOOP =================

for i = 1:final_length

    fprintf("Time step %d / %d\n",i,final_length)

    I_val = irrigation_profile(i);

    [t,H_vals] = ode15s(@(t,H) pde_model(H,I_val),time_span,H_initial);

    H_state = H_vals(end,:);

    H_initial = H_vals(end,:)';

    H2 = H_initial(1);

    H1 = fsolve('algebric_equation',H1);

    H_surface = H1;

    %% ===== CREATE FULL 26 NODE VECTOR =====

    H_full = zeros(1,26);

    H_full(1) = H_surface;
    H_full(2:25) = H_state;
    H_full(26) = H_state(end);

    %% ===== STORE DATA =====

    for j = 1:26

        theta_val = calc_soil_moisture(H_full(j));

        new_row = [i depth_vec(j) irrigation_profile(i) H_full(j) theta_val];

        data = [data; new_row];

    end

end

%% ================= SAVE DATASET =================

dataset = array2table(data,...
'VariableNames',{'time','depth','irrigation','H','theta'});

writetable(dataset,'Richards_PINN_dataset_singlerun.csv')

disp("Dataset generated successfully")

disp("Total samples:")
disp(size(dataset,1))