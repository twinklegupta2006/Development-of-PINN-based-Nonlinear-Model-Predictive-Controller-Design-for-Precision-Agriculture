function [dH_dt] = pde_model(H, I_val)
    
global alpha Kc ET0 Z_r delZ   P_t H1 H2   

    % Number of nodes (h1 to h26)
    N = length(H);
    
    % Initialize the derivative vector
    dH_dt = zeros(N, 1);
    
    % Assume no precipitation
    P_t = 0;  

    % % Boundary condition at the top (h1)
    % H(1) = (delZ * (1 + (I_val + P_t) / K_function(H(1))) + H(2));  % Forward difference
    % 

     H2 = H(1);

    H1 = fsolve('algebric_equation',H1);

    % % Boundary condition at the bottom (h26)
    % H(N) = H(N-1);  % Backward difference (h26 = h25)

    term111 = (K_function(H(1)) / (C_function(H(1)) * delZ)) * ((H(2) - 2*H(1) + H1) / delZ);

   % Get Jacobian value for K derivative
        gradK11 = Num_Jacobian_K(@K_function, H(1));  % Use function handle

        H_diff_term = (H(2) - H(1)) / delZ;

        % Compute the finite difference for the first derivative term
        term211 = (1 / C_function(H(1))) * gradK11 * H_diff_term * (H_diff_term + 1);

         C_011 = (alpha * Kc * ET0) / Z_r;


    dH_dt(1) = (term111 + term211 - C_011/C_function(H(1)));

    
    % Loop through all nodes to set up the equations (skip boundaries at top and bottom)


    for n = 2:N-1  % Skip boundary conditions at top (h1) and bottom (hN)
        
        % Compute the finite differences for the second derivative term
        term1 = (K_function(H(n)) / (C_function(H(n)) * delZ)) * ((H(n+1) - 2*H(n) + H(n-1)) / delZ);

        % Get Jacobian value for K derivative
        gradK = Num_Jacobian_K(@K_function, H(n));  % Use function handle

        H_diff_term = (H(n+1) - H(n)) / delZ;
        
        % Compute the finite difference for the first derivative term
        term2 = (1 / C_function(H(n))) * gradK * H_diff_term * (H_diff_term + 1);
        
        % % Small Gaussian noise
        % noise = randn * 1e-9;  % Adjust the scale to keep it minimal

        C_0 = (alpha * Kc * ET0) / Z_r;
        
        % The equation for dh_n/dt
         dH_dt(n) = term1 + term2 + - C_0/C_function(H(n));

    end

         term11 = (K_function(H(24)) / (C_function(H(24)) * delZ)) * ((H(24) - 2*H(24) + H(23)) / delZ);
    
   % Get Jacobian value for K derivative
        gradK1 = Num_Jacobian_K(@K_function, H(24));  % Use function handle

        H_diff_term = (H(24) - H(24)) / delZ;
        
        % Compute the finite difference for the first derivative term
        term21 = (1 / C_function(H(24))) * gradK1 * H_diff_term * (H_diff_term + 1);
        
         C_01 = (alpha * Kc * ET0) / Z_r;


    dH_dt(24) = term11 + term21 - C_01/C_function(H(24));

    

    % dH_dt(25) = H(1)-(delZ * (1 + (I_val + P_t) / K_function(H(1))) + H(2));