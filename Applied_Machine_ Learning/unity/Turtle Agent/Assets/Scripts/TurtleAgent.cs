using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

public class TurtleAgent : Agent
{
    // Reference to the goal object. This will be assigned in the Unity Inspector.
    [SerializeField] private Transform _goal;

    // These values control how fast the turtle moves and rotates.
    [SerializeField] private float _moveSpeed = 1.5f;
    [SerializeField] private float _rotationSpeed = 180f;

    // Renderer is used to change the turtle colour when it hits the wall.
    private Renderer _renderer;

    // These variables help us track training progress.
    private int _currentEpisode = 0;
    private float _cumulativeReward = 0f;

    public override void Initialize()
    {
        // Get the turtle's Renderer component so we can change its colour.
        _renderer = GetComponent<Renderer>();

        // Initialise episode and reward counters.
        _currentEpisode = 0;
        _cumulativeReward = 0f;
    }

    public override void OnEpisodeBegin()
    {
        // A new episode starts each time the agent succeeds, fails, or reaches Max Step.
        _currentEpisode++;
        _cumulativeReward = 0f;

        // Reset turtle colour to blue at the start of each episode.
        if (_renderer != null)
        {
            _renderer.material.color = Color.blue;
        }

        // Reset turtle and goal positions.
        SpawnObjects();
    }

    private void SpawnObjects()
    {
        // Reset turtle rotation and place it at the centre of the environment.
        transform.localRotation = Quaternion.identity;
        transform.localPosition = new Vector3(0f, 0.15f, 0f);

        // Create a random direction and distance for the goal.
        float randomAngle = Random.Range(0f, 360f) * Mathf.Deg2Rad;
        float randomDistance = Random.Range(1f, 3.5f);

        Vector3 randomDirection = new Vector3(Mathf.Cos(randomAngle), 0f, Mathf.Sin(randomAngle));
        Vector3 goalPosition = transform.localPosition + randomDirection * randomDistance;

        // Keep the goal slightly above the ground.
        _goal.localPosition = new Vector3(goalPosition.x, 0.3f, goalPosition.z);
    }

    public override void CollectObservations(VectorSensor sensor)
    {
      
        //float goalPosX_normalized = _goal.localPosition.x / 5f;
        //float goalPosZ_normalized = _goal.localPosition.z / 5f;

        
        //float turtlePosX_normalized = transform.localPosition.x / 5f;
        //float turtlePosZ_normalized = transform.localPosition.z / 5f;


        //float turtleRotation_normalized = (transform.localRotation.eulerAngles.y / 360f) * 2f - 1f;

      
        //sensor.AddObservation(goalPosX_normalized);
        //sensor.AddObservation(goalPosZ_normalized);
        //sensor.AddObservation(turtlePosX_normalized);
        //sensor.AddObservation(turtlePosZ_normalized);
        //sensor.AddObservation(turtleRotation_normalized);
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
     
        MoveAgent(actions.DiscreteActions);

        AddReward(-2f / MaxStep);

        _cumulativeReward = GetCumulativeReward();
    }

    public void MoveAgent(ActionSegment<int> act)
    {
        var action = act[0];

        switch (action)
        {
            case 0:
                // Do nothing.
                break;

            case 1:
                // Move forward.
                transform.position += transform.forward * _moveSpeed * Time.deltaTime;
                break;

            case 2:
                // Rotate left.
                transform.Rotate(0f, -_rotationSpeed * Time.deltaTime, 0f);
                break;

            case 3:
                // Rotate right.
                transform.Rotate(0f, _rotationSpeed * Time.deltaTime, 0f);
                break;
        }
    }

    private void OnTriggerEnter(Collider other)
    {
        // If the turtle enters the goal trigger zone, the episode succeeds.
        if (other.gameObject.CompareTag("goal"))
        {
            GoalReached();
        }
    }

    private void GoalReached()
    {
        // Positive reward for reaching the goal.
        AddReward(1.0f);

        _cumulativeReward = GetCumulativeReward();

        // End the episode and reset the environment.
        EndEpisode();
    }

    private void OnCollisionEnter(Collision collision)
    {
        // Penalise the turtle when it hits a wall.
        if (collision.gameObject.CompareTag("wall"))
        {
            AddReward(-0.05f);

            // Change colour to red to visually show collision.
            if (_renderer != null)
            {
                _renderer.material.color = Color.red;
            }
        }
    }

    private void OnCollisionStay(Collision collision)
    {
        // Continue penalising the turtle while it stays in contact with a wall.
        if (collision.gameObject.CompareTag("wall"))
        {
            AddReward(-0.01f * Time.fixedDeltaTime);
        }
    }

    private void OnCollisionExit(Collision collision)
    {
        // Reset colour when the turtle leaves the wall.
        if (collision.gameObject.CompareTag("wall"))
        {
            if (_renderer != null)
            {
                _renderer.material.color = Color.blue;
            }
        }
    }
}