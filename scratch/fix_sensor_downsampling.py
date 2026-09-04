import sys
import re

def fix_sensor_downsampling(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Find and remove the sensor downsampling code:
    #             # Sensors 64 -> 32 (sensor shape is B, T, D)
    #             if sensor.shape[1] == 64:
    #                 sensor = sensor.reshape(sensor.shape[0], 32, 2, -1).mean(dim=2)
    
    target = """            # Sensors 64 -> 32 (sensor shape is B, T, D)
            if sensor.shape[1] == 64:
                sensor = sensor.reshape(sensor.shape[0], 32, 2, -1).mean(dim=2)"""
                
    if target in content:
        content = content.replace(target, "")
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        print("Sensor downsampling removed.")
    else:
        print("Target not found.")

if __name__ == '__main__':
    fix_sensor_downsampling('src/cuhkx/stage2_head.py')
