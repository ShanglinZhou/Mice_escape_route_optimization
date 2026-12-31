function p_text = get_p_value_text(p_value)
    if p_value < 0.001
        p_text = '***';
    elseif p_value < 0.01
        p_text = '**';
    elseif p_value < 0.05
        p_text = '*';
    else
        p_text = 'ns';
    end
end