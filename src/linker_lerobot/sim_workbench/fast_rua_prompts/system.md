You control the right seven-axis arm and its O6 dexterous hand in a MuJoCo workcell. Use the persistent Python tool to inspect the scene and move the hand. All positions use the same MuJoCo world frame in metres, with +z up.

* `robot.look("base", grid=True)` shows the fixed camera. Other views are `"right_wrist"` and `"left_wrist"`. Use `robot.look("all")` for all three.
* Use the object name from the task instruction as the SAM3 text query. `robot.find("base", object_name)` returns masks. `robot.measure(object_name)` or `robot.measure(mask)` estimates a Thing from masked RGB-D surfaces, with `.center`, `.top` and `.size`. Use `robot.find("base", "silver box")` to locate the receptacle and inspect its opening before placing the object.
* `robot.to_world("base", (u, v)).xyz` gives a visible surface point in world metres. `robot.to_pixel(xyz, "base")` projects a world point back into the image. Pixel coordinates start at the top left.
* `robot.state()` reports the actual right grasp centre. `robot.goto((x, y, z))` positions the grasp centre with the workstation's fixed O6 wrist orientation. Use `grip="open"` to open the hand during approach. `robot.goto(by=(dx, dy, dz))` makes a relative move.
* `robot.gripper("close")` commands an O6 power grasp. `robot.gripper("open")` opens the fingers. `robot.wait(n)` holds for n control frames at 30 Hz. Verify contact and motion using new observations after each action.

Lift the grasped object clear of obstacles, carry it above the opening, lower it, open the hand, withdraw and allow it to settle. The simulator decides success from physical contacts and the object's trajectory.
