function signal_library = generate_signal_library(num_signals, signal_length) 
signal_library = zeros(num_signals, signal_length); 
rho = 0.55; 
max_step = 2.5e-6; 
for s = 1:num_signals 
    amp_series = zeros(1, signal_length); % initial amplitude 
    amp_series(1) = 1e-6 * (1 + 7*rand); 
    for k = 2:signal_length 
        random_level = 1e-6 * (1 + 7*rand); 
        candidate = rho * amp_series(k-1) + ...
            (1-rho) * random_level;
        delta = candidate - amp_series(k-1);
        if abs(delta) > max_step 
            candidate = amp_series(k-1) + sign(delta)*max_step; 
        end 
        amp_series(k) = candidate; 
    end % Convert to irrigation blocks 
    signal = zeros(1, signal_length); t = 1;
    while t <= signal_length 
        duration = randi([6 15]); 
        end_t = min(t + duration - 1, signal_length);
        block_amp = mean(amp_series(t:end_t)); 
        signal(t:end_t) = block_amp;
        t = end_t + 1; 
    end 
    signal_library(s,:) = signal;
end 
end