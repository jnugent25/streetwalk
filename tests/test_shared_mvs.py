import unittest
from types import SimpleNamespace
from shared_mvs import cross_panorama_sources


class SourceSelectionTest(unittest.TestCase):
    def test_sources_are_different_positions_and_mutually_supported(self):
        names=['cam03/frame0000.png','cam04/frame0000.png','cam03/frame0001.png','cam03/frame0002.png']
        images={i:SimpleNamespace(name=n,has_pose=True) for i,n in enumerate(names)}
        # Each repeated observation has a shared, cross-position correspondence.
        points={i:SimpleNamespace(track=SimpleNamespace(elements=[SimpleNamespace(image_id=j) for j in range(4)])) for i in range(3)}
        model=SimpleNamespace(images=images,points3D=points)
        selected=cross_panorama_sources(model,names)
        self.assertEqual(set(selected),set(names))
        for name,sources in selected.items():
            frames=[source.split('/')[-1] for source,_ in sources]
            self.assertNotIn(name.split('/')[-1],frames)
            self.assertEqual(len(frames),len(set(frames)))
            self.assertGreaterEqual(len(frames),2)

    def test_same_position_only_has_no_stereo_sources(self):
        names=['cam03/frame0000.png','cam04/frame0000.png']
        images={i:SimpleNamespace(name=n,has_pose=True) for i,n in enumerate(names)}
        pts={i:SimpleNamespace(track=SimpleNamespace(elements=[SimpleNamespace(image_id=0),SimpleNamespace(image_id=1)])) for i in range(3)}
        self.assertEqual(cross_panorama_sources(SimpleNamespace(images=images,points3D=pts),names),{})

if __name__=='__main__': unittest.main()
