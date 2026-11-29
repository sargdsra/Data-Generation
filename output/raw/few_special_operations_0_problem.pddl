(define (problem special-operations-01)
  (:domain special_operations)
  (:objects
    operator-1 operator-2 - operator
    bldg-staging bldg-courtyard bldg-target - building
    hostile-leader - target
  )
  (:init
    (at operator-1 bldg-staging)
    (at operator-2 bldg-staging)
    (adjacent bldg-staging bldg-courtyard)
    (adjacent bldg-courtyard bldg-target)
    (target-in hostile-leader bldg-target)
  )
  (:goal (captured hostile-leader))
)