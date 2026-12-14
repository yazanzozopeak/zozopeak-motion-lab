import unittest
import cv2, numpy as np
from motion_color import COLORS, direction, flow, render_legend

class MotionTests(unittest.TestCase):
    def test_each_direction_and_tie_rule(self):
        for x,y,name in ((0,-4,"UP"),(0,4,"DOWN"),(4,0,"RIGHT"),(-4,0,"LEFT"),(2,-2,"RIGHT")):
            self.assertEqual(direction(x,y),name)
        self.assertEqual(len(set(COLORS.values())),4)
    def test_recover_motion_and_static(self):
        img=cv2.GaussianBlur(np.random.default_rng(2026).integers(12,220,(220,360),dtype=np.uint8),(3,3),0)
        for x,y in ((0,0),(0,-4),(0,4),(4,0),(-4,0)):
            shift=cv2.warpAffine(img,np.float32([[1,0,x],[0,1,y]]),(360,220),borderMode=cv2.BORDER_REFLECT)
            p,d=flow(img,shift,None)
            self.assertGreater(len(p),25)
            np.testing.assert_allclose(np.median(d,axis=0),[x,y],atol=.25)
    def test_legend_draws_four_colors(self):
        im=np.zeros((220,360,3),np.uint8)
        render_legend(im)
        for color in COLORS.values():
            self.assertTrue(np.any(np.max(np.abs(im.astype(int)-color),axis=2)<15))

if __name__=='__main__':
    unittest.main()
