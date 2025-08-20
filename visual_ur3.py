import numpy as np
import math
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# --- Updated Denavit-Hartenberg (DH) parameters for the UR3e robot ---
# d: offset along previous z to the common normal
# a: length of the common normal
# alpha: angle about common normal, from old z axis to new z axis
UR3e_DH_PARAMS = {
    'd': [0.15185, 0,       0,       0.13105, 0.08535, 0.09210],
    'a': [0,       -0.24355, -0.21320, 0,       0,       0      ],
    'alpha': [math.pi/2, 0, 0, math.pi/2, -math.pi/2, 0]
}

# --- Example joint angles (theta) in radians ---
# Replace these with your measured or desired joint angles
# theta_example = np.array([
#     0.000323574088,
#    -1.572905370000,
#    -1.585441410000,
#     3.142124180000,
#    -1.570932210000,
#     5.200820070000  # this last value seems large—ensure it's in radians!
# ])
theta_example = np.array([ 6.67472631e-02, -2.04234487e+00, -1.11912758e+00,  2.83626795e+00,
       -1.11183387e+00,  5.12057576e+02])

def get_transformation_matrix(theta_i, d_i, a_i, alpha_i):
    """
    Calculates the transformation matrix for a single joint using DH parameters.
    """
    c_theta = np.cos(theta_i)
    s_theta = np.sin(theta_i)
    c_alpha = np.cos(alpha_i)
    s_alpha = np.sin(alpha_i)

    T = np.array([
        [ c_theta, -s_theta * c_alpha,  s_theta * s_alpha, a_i * c_theta ],
        [ s_theta,  c_theta * c_alpha, -c_theta * s_alpha, a_i * s_theta ],
        [       0,           s_alpha,           c_alpha,          d_i    ],
        [       0,                 0,                 0,            1    ]
    ])
    return T

def forward_kinematics(dh_params, joint_angles):
    """
    Calculates the position of each joint in the robot arm.
    Returns an (N+1)x3 array of [x,y,z] positions from base (0) to end-effector (N).
    """
    T_cumulative = np.eye(4)
    num_joints = len(joint_angles)
    joint_positions = np.zeros((num_joints + 1, 3))

    for i in range(num_joints):
        T_i = get_transformation_matrix(
            joint_angles[i],
            dh_params['d'][i],
            dh_params['a'][i],
            dh_params['alpha'][i]
        )
        T_cumulative = T_cumulative @ T_i
        joint_positions[i+1, :] = T_cumulative[:3, 3]

    return joint_positions

def visualize_robot_3d(joint_positions):
    """
    Creates a 3D plot of the robot arm from its joint positions,
    showing the actual physical structure with Link 1 offset.
    """
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    x, y, z = joint_positions[:,0], joint_positions[:,1], joint_positions[:,2]

    # Plot robot arm links and joints (excluding the virtual link between joint 1 and 2)
    # Plot base to joint 1
    ax.plot([x[0], x[1]], [y[0], y[1]], [z[0], z[1]], 'o-', linewidth=3, markersize=8, color='blue')
    
    # Plot joint 2 to end-effector (skipping the virtual link between joint 1 and 2)
    ax.plot(x[2:], y[2:], z[2:], 'o-', linewidth=3, markersize=8, color='blue')
    
    # Add joint markers
    ax.scatter(x[0], y[0], z[0], c='black', s=100, label='Base', zorder=5)
    ax.scatter(x[1], y[1], z[1], c='blue', s=100, zorder=5)
    ax.scatter(x[-1], y[-1], z[-1], c='red', s=100, label='End-Effector', zorder=5)
    
    # Draw actual physical Link 1 (offset by 200mm from virtual link)
    if len(joint_positions) >= 3:  # Need at least 3 points: base, joint1, joint2
        # Get the direction of virtual Link 1 (from joint 1 to joint 2)
        virtual_link1_dx = x[2] - x[1]  # joint2 - joint1
        virtual_link1_dy = y[2] - y[1]  # joint2 - joint1
        virtual_link1_dz = z[2] - z[1]  # joint2 - joint1
        virtual_link1_length = np.sqrt(virtual_link1_dx**2 + virtual_link1_dy**2 + virtual_link1_dz**2)
        
        if virtual_link1_length > 0:
            # Normalize the direction vector
            virtual_link1_dx_norm = virtual_link1_dx / virtual_link1_length
            virtual_link1_dy_norm = virtual_link1_dy / virtual_link1_length
            virtual_link1_dz_norm = virtual_link1_dz / virtual_link1_length
            
            # Calculate perpendicular offset (200mm = 0.200m) in the opposite direction
            offset_distance = 0.200  # 200mm offset
            # Use a perpendicular direction (simplified - you can adjust this based on actual robot geometry)
            offset_x = 0  # No offset in X direction for this example
            offset_y = virtual_link1_dz_norm * offset_distance  # Offset in Y direction
            offset_z = -virtual_link1_dy_norm * offset_distance  # Offset in Z direction
            
            # Calculate actual physical link endpoints (from joint 1 to joint 2)
            actual_link1_start_x = x[1] + offset_x  # joint1 with offset
            actual_link1_start_y = y[1] + offset_y  # joint1 with offset
            actual_link1_start_z = z[1] + offset_z  # joint1 with offset
            actual_link1_end_x = x[2] + offset_x    # joint2 with offset
            actual_link1_end_y = y[2] + offset_y    # joint2 with offset
            actual_link1_end_z = z[2] + offset_z    # joint2 with offset
            
            # Draw actual physical Link 1 (blue like other links)
            ax.plot([actual_link1_start_x, actual_link1_end_x], 
                   [actual_link1_start_y, actual_link1_end_y], 
                   [actual_link1_start_z, actual_link1_end_z], 
                   '-', linewidth=3, color='blue', alpha=0.8)
            
            # Draw connection lines from joints to actual link (blue like other links)
            # Connect Joint 1 to actual link start
            ax.plot([x[1], actual_link1_start_x], 
                   [y[1], actual_link1_start_y], 
                   [z[1], actual_link1_start_z], 
                   '-', linewidth=2, color='blue', alpha=0.7)
            
            # Connect Joint 2 to actual link end
            ax.plot([x[2], actual_link1_end_x], 
                   [y[2], actual_link1_end_y], 
                   [z[2], actual_link1_end_z], 
                   '-', linewidth=2, color='blue', alpha=0.7)
    
    # Joint names matching physical joints 0–6 (base is joint 0)
    joint_names = [
        'Joint 0 (base)',
        'Joint 1 (shoulder)',
        'Joint 2 (elbow)',
        'Joint 3 (wrist 1)',
        'Joint 4 (wrist 2)',
        'Joint 5 (wrist 3)',
        'End-Effector'
    ]
    
    # Add joint labels with coordinates
    for idx, (xi, yi, zi) in enumerate(joint_positions):
        label = f"{joint_names[idx]}\n({xi:.3f}, {yi:.3f}, {zi:.3f})"
        ax.text(xi, yi, zi, label, size=8, color='black')

    # Equal aspect ratio
    max_range = np.max([
        x.max()-x.min(),
        y.max()-y.min(),
        z.max()-z.min()
    ]) / 2.0
    mid_x, mid_y, mid_z = np.mean(x), np.mean(y), np.mean(z)
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('UR3e Robot 3D Visualization with Actual Link 1 (200mm offset)')
    ax.legend()
    ax.grid(True)
    plt.show()

if __name__ == '__main__':
    # 1. Compute forward kinematics with the true UR3e parameters
    positions = forward_kinematics(UR3e_DH_PARAMS, theta_example)

    # 2. Print joint positions
    print("Joint Positions (x, y, z) in meters:")
    for i, pos in enumerate(positions):
        print(f"  Joint {i}: {pos}")

    # 3. Visualize the robot in 3D
    visualize_robot_3d(positions)
