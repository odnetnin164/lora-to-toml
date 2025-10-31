import launch
import os

req_file = os.path.join(os.path.dirname(os.path.realpath(__file__)), "requirements.txt")

with open(req_file) as file:
    for package in file:
        try:
            package = package.strip()
            if package and not package.startswith('#'):
                if not launch.is_installed("tomli_w"):
                    launch.run_pip(f"install {package}", f"lora-to-toml requirement: {package}")
        except Exception as e:
            print(e)
            print(f'Warning: Failed to install {package}, lora-to-toml may not work.')
