import os

if __name__ == "__main__":
    ip = input("Enter UR3 robot IP address: ")
    response = os.system(f"ping -c 1 {ip}")
    if response == 0:
        print(f"UR3 robot at {ip} is reachable (ping successful).")
    else:
        print(f"UR3 robot at {ip} is NOT reachable (ping failed).") 