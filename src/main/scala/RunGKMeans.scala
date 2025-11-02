import org.apache.spark.sql.SparkSession
import org.apache.spark.ml.linalg.Vectors
import com.massivedatascience.clusterer.ml.GeneralizedKMeans

object RunGKMeans {
    def main(args: Array[String]): Unit = {
        val spark = SparkSession.builder()
        .appName("gkmeans-test")
        .master("local[*]")
        .getOrCreate()

        import spark.implicits._

        val df = spark.createDataFrame(Seq(
        Tuple1(Vectors.dense(0.0, 0.0)),
        Tuple1(Vectors.dense(1.0, 1.0)),
        Tuple1(Vectors.dense(9.0, 8.0)),
        Tuple1(Vectors.dense(8.0, 9.0))
        )).toDF("features")

        val gkm = new GeneralizedKMeans()
        .setK(2)
        .setDivergence("squaredEuclidean")
        .setAssignmentStrategy("auto")
        .setMaxIter(20)

        val model = gkm.fit(df)
        val pred = model.transform(df)
        pred.show(false)

        spark.stop()
    }
}
