function C_val = C_function(h)

global theta_s theta_r alpha n

m = 1 - 1/n;

Se = (1 + (alpha*abs(h)).^n).^(-m);

C_val = (theta_s-theta_r) .* ...
        alpha*n*m .* ...
        (alpha*abs(h)).^(n-1) .* ...
        Se.^(1/m+1);

end
