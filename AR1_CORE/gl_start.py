"""Prime the Windows graphics driver before importing MuJoCo and NumPy."""
import os
import atexit

_window = None

def prime():
    global _window
    if _window or os.name != 'nt' or os.getenv('MUJOCO_GL','glfw').lower()!='glfw':
        return
    import glfw
    if not glfw.init():
        raise RuntimeError('GLFW initialization failed')
    glfw.window_hint(glfw.VISIBLE,glfw.FALSE)
    _window=glfw.create_window(64,64,'AR1',None,None)
    if not _window:
        raise RuntimeError('GLFW context creation failed')
    atexit.register(glfw.destroy_window,_window)
    marker=os.environ.pop('AR1_GL_READY',None)
    if marker:
        with open(marker,'x'):
            pass
