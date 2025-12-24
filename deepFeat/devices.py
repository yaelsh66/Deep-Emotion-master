import bluetooth

nearby_devices = bluetooth.discover_devices(lookup_names=True, lookup_uuids=True)

for addr, name in nearby_devices:
    print(f"Device Name: {name}, MAC Address: {addr}")