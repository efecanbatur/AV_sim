import carla
client = carla.Client("localhost", 2000)
client.set_timeout(20.0)
world = client.get_world()
s = world.get_settings()
s.synchronous_mode = False
s.fixed_delta_seconds = None
world.apply_settings(s)
client.get_trafficmanager(8000).set_synchronous_mode(False)
actors = world.get_actors()
ids = [a.id for a in actors.filter("sensor.*")] + [a.id for a in actors.filter("vehicle.*")]
client.apply_batch([carla.command.DestroyActor(i) for i in ids])
print("CARLA back in asynchronous mode, removed %d actors" % len(ids))
