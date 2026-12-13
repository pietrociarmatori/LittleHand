class NetArchitectureConfiguration:
    # coarse grained configurations
    net_input_size: int = 64

    swiglu1_input_size: int = 64
    swiglu1_hidden_size: int = 171
    swiglu1_output_size: int = 64

    swiglu2_input_size: int = 64
    swiglu2_hidden_size: int = 86
    swiglu2_output_size: int = 64

    # TWEAK THIS IF YOU WANT TO CHANGE THE NUMBER OF RECOGNISED HAND GESTURES
    net_output_size: int = 24

    # fine grained configurations
    swiglu1_up_input_size: int = net_input_size
    swiglu1_up_output_size: int = swiglu1_hidden_size

    swiglu1_gate_input_size: int = net_input_size
    swiglu1_gate_output_size: int = swiglu1_hidden_size

    swiglu1_down_input_size: int = swiglu1_hidden_size
    swiglu1_down_output_size: int = swiglu1_output_size

    rmsnorm1_size: int = net_input_size

    swiglu2_up_input_size: int = rmsnorm1_size
    swiglu2_up_output_size: int = swiglu2_hidden_size

    swiglu2_gate_input_size: int = rmsnorm1_size
    swiglu2_gate_output_size: int = swiglu2_hidden_size

    swiglu2_down_input_size: int = swiglu2_hidden_size
    swiglu2_down_output_size: int = swiglu2_output_size

    rmsnorm2_size: int = swiglu1_output_size

    final_linear_input_size: int = rmsnorm2_size
    final_linear_output_size: int = net_output_size
