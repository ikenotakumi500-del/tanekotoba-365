using System;
using System.IO;
using System.Text;
using Tanekotoba;

class Trainer {
    static int Main(string[] args) {
        Console.OutputEncoding = new UTF8Encoding(false);
        try {
            if(args.Length==3 && args[0]=="ask") {
                Console.WriteLine(Model.Load(args[1]).Reply(args[2])); return 0;
            }
            if(args.Length==3 && args[0]=="eval") {
                var m=Model.Load(args[1]); var pairs=Pair.Read(args[2]); int exact=0;
                foreach(var p in pairs) {
                    string generated=m.Reply(p.Question);
                    if(generated==p.Answer) exact++;
                    Console.WriteLine(p.Question+"\t"+generated+"\t"+(generated==p.Answer?"OK":"-"));
                }
                Console.WriteLine("exact="+exact+"/"+pairs.Count); return 0;
            }
            if(args.Length!=4 || (args[0]!="new" && args[0]!="resume")) {
                Console.Error.WriteLine("new|resume lessons.tsv model.tane epochs / ask model.tane question / eval model.tane heldout.tsv"); return 2;
            }
            bool fresh=args[0]=="new";
            if(fresh && File.Exists(args[2])) throw new IOException("保存先にはモデルが既にあります。別のファイル名を使ってください。");
            int count=Int32.Parse(args[3]);
            if(count<1) throw new ArgumentException("周回数は1以上です。");
            var pairsToTrain=Pair.Read(args[1]); var model=fresh?new Model():Model.Load(args[2]);
            bool stop=false; Console.CancelKeyPress += delegate(object s,ConsoleCancelEventArgs e) { e.Cancel=true; System.Threading.Volatile.Write(ref stop,true); };
            model.Train(pairsToTrain,count,delegate(int epoch,double loss) {
                if(epoch%5==0 || epoch==1) {
                    Console.WriteLine("epoch={0} loss={1:F4} examples={2} params={3}",epoch,loss,pairsToTrain.Count,model.Parameters);
                    model.Save(args[2]);
                }
            },delegate { return System.Threading.Volatile.Read(ref stop); });
            model.Save(args[2]); return 0;
        } catch(Exception ex) { Console.Error.WriteLine(ex.Message); return 1; }
    }
}
