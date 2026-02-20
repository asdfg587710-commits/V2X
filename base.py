from __future__ import print_function
import os


class BaseModel(object):

    def __init__(self, config):
        self._saver = None
        self.config = config
        
        try:
            self._attr = config.__dict__['__flags']
        except:
            self._attr = class_var(config)
            
        self.config = config
        for attr in self._attrs:
            name = attr if not attr.startswith('_') else attr[1:]
            setattr(self, name, getattr(self.config, attr))
            
            
            
        def save_model(self, step=None):
            print(" [*] Saving checkpoints...")
            model_name = type(self).__name__

            if not os.path.exists(self.checkpoint_dir):
                os.makedirs(self.checkpoint_dir)
            self.saver.save(self.sess, self.checkpoint_dir, global_step=step)

    def load_model(self):
        print(" [*] Loading checkpoints...")
        print(" [!] Legacy TensorFlow checkpoint loading is disabled in PyTorch mode")
        return False

    @property
    def checkpoint_dir(self):
        return os.path.join('checkpoints', self.model_dir)

    @property
    def model_dir(self):
        model_dir = self.config.env_name
        for k, v in self._attrs.items():
            if not k.startswith('_') and k not in ['display']:
                model_dir += "/%s-%s" % (k, ",".join([str(i) for i in v])
                    if type(v) == list else v)
        return model_dir + '/'

    @property
    def saver(self):
        if self._saver == None:
            self._saver = None
        return self._saver
