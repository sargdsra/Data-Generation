(define (problem ground-maneuver-01)
  (:domain ground_maneuver)
  (:objects
    company-1 - unit
    wp-1 wp-2 wp-3 - waypoint
    bridge-main - objective
  )
  (:init
    (at company-1 wp-1)
    (connected wp-1 wp-2) (connected wp-2 wp-1)
    (connected wp-2 wp-3) (connected wp-3 wp-2)
    (blocked wp-2)
    (objective-at bridge-main wp-3)
  )
  (:goal (secured bridge-main))
)