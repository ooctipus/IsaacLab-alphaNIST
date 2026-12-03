* Added ``grasped_near_assembled`` resets with finger-pad fitting, physical settling, and entry-yaw checks.
  Kept ``start_near_assembled`` for imperfect-grasp recovery. Regenerate reset banks to include the new
  category; existing category indices were preserved.
* Prioritized an equal share of distinct reset states for every reset type and object, within a bounded proposal
  budget, and reported cells that fell short.
